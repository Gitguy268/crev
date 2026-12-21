"""Private T4 training entry point. The launcher prepends the device check and config."""
import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import time

import torch
from PIL import Image
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download
from transformers import SmolVLMModel
from train.model import BASE, REVISION, DecisionHead, encode
from train.objective import loss
from train.validation import validate


def read_inputs(root, manifest_hash, split="train"):
    training = split == "train"
    path, = root.rglob("inputs.json" if training else split+".json")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest_hash
    files = json.loads(path.read_bytes())
    for name, digest in files.items():
        with (path.parent / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest, name
    filename = "curriculum.jsonl" if training else "cases.jsonl"
    examples = list(map(json.loads, (path.parent / filename).read_bytes().splitlines()))
    if training:
        assert len(examples) == 8160
    else:
        assert examples and all(row["split"] == split for row in examples)
    media = {}
    for name in files:
        if name.endswith(".jsonl") and name != filename:
            with (path.parent / name).open("rb") as f:
                for line in f:
                    key, b64 = json.loads(line)
                    media[key] = base64.b64decode(b64, validate=True)
    needed = {key for ex in examples for key in ex["frames_sha256"]}
    needed.update(k for ex in examples for k in ex.get("stress",{}).get("injected_frames_sha256",[]))
    assert set(media) == needed
    return examples, media


def snapshot(step, head, optimizer, scheduler, scaler, ema, config):
    base,revision=config.get("encoder",(BASE,REVISION))
    return dict(step=step, dataloader_step=step*config["batch"], config=config, backbone=base,
                revision=revision, model=head.state_dict(), optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), ema=ema,
                python_rng=random.getstate(), cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all())


def restore(file, head, optimizer, scheduler, scaler, ema, config):
    state = torch.load(file, map_location="cpu", weights_only=True)
    base,revision=config.get("encoder",(BASE,REVISION))
    assert state["config"] == config and state["revision"] == revision and state["backbone"] == base
    assert state["step"] * config["batch"] == state["dataloader_step"]
    for k, module in [("model", head), ("optimizer", optimizer), ("scheduler", scheduler), ("scaler", scaler)]:
        module.load_state_dict(state[k])
    for key, tensor in ema.items():
        tensor.copy_(state["ema"][key])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["step"]


def run(config, start, versions, devices, stop_s, parent=None, pause=None):
    assert versions == config["versions"], versions
    root = Path("/kaggle/input")
    examples, media = read_inputs(root, config["manifest"])
    seed = config["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    tokenfile = hf_hub_download(BASE, "tokenizer.json", revision=REVISION)
    assert hashlib.sha256(Path(tokenfile).read_bytes()).hexdigest() == config["vocab_sha256"]
    tokenizer = Tokenizer.from_file(tokenfile)
    backbone = SmolVLMModel.from_pretrained(BASE, revision=REVISION, dtype=torch.float16,
        trust_remote_code=False, use_safetensors=True, attn_implementation="sdpa").eval().cuda()
    backbone.requires_grad_(False)
    head = DecisionHead().cuda()
    total = sum(p.numel() for m in (backbone, head) for p in m.parameters())
    assert total == 460994498
    sanity, batch = config["sanity"], config["batch"]
    if sanity:
        examples = [next(x for x in examples if x["domain"] == d and len(x["questions"]) == 5
                         and x["lang"] == "en") for d in ("gui", "documents")]
        assert batch == len(examples)
    assert len(examples) % batch == 0
    size = len(examples)//batch
    steps = size*config["epochs"]
    optimizer = torch.optim.AdamW(head.parameters(), lr=config["lr"], weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=config["lr"]*.05)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    ema = {k:v.clone() for k,v in head.state_dict().items()}
    training = head, optimizer, scheduler, scaler, ema, config
    cache, order = {}, []
    step, epoch = 0, -1
    prior = list(root.rglob("checkpoint.pt"))
    if parent:
        file, = prior
        assert hashlib.sha256(file.read_bytes()).hexdigest() == parent["sha256"]
        step = restore(file, *training)
        assert step == parent["step"] and scheduler.last_epoch == step and optimizer.state
    else:
        assert not prior
    if not sanity and not pause:
        validation, val_media = read_inputs(root, config["validation"], "validation")
        assert len(validation) == 851
        assert set(val_media).isdisjoint(media)
        val_head = DecisionHead().eval().cuda()
        val_cache = {}
    report = dict(versions=versions, devices=devices, parameters=total, start_step=step,
                  samples=len(examples), steps=steps, losses=[], skipped_updates=0)
    report.update(parent=parent, validation=[])
    print("verified", report, flush=True)

    def save_step():
        torch.save(snapshot(step, *training), "checkpoint.partial")
        os.replace("checkpoint.partial", "checkpoint.pt")
        report.update(step=step, seconds=time.monotonic()-start, peak=torch.cuda.max_memory_allocated(),
                      checkpoint=hashlib.sha256(Path("checkpoint.pt").read_bytes()).hexdigest())
        Path("runtime.json").write_text(json.dumps(report, allow_nan=False, indent=2))
        print("saved", step, report["seconds"], flush=True)
        return time.monotonic()

    def features(i, train=True):
        rows, blobs, store = (examples, media, cache) if train else (validation, val_media, val_cache)
        if i not in store:
            row = rows[i]
            images = [Image.open(io.BytesIO(blobs[key])).convert("RGB") for key in row["frames_sha256"]]
            pair = encode(backbone, tokenizer, row["state"], images, row["questions"], augment=train)
            store[i] = tuple(x.cpu() for x in pair)
        return tuple(x.cuda() for x in store[i])

    replay = None
    last = start
    while step < steps:
        if time.monotonic()-start >= stop_s:
            save_step()
            return
        if step//size != epoch:
            epoch = step//size
            order = list(range(len(examples)))
            random.Random(seed+epoch).shuffle(order)
        begin = step%size*batch
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0
        for i in order[begin:begin+batch]:
            encoded = features(i)
            with torch.autocast("cuda", dtype=torch.float16):
                out = head(*encoded)
            value = loss(out, examples[i]["questions"], sanity) / batch
            batch_loss += value.detach()
            scaler.scale(value).backward()
        scalar = batch_loss.item()
        assert math.isfinite(scalar)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
        previous = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < previous:
            report["skipped_updates"] += 1
            assert report["skipped_updates"] < 100
            continue
        scheduler.step()
        step += 1
        with torch.no_grad():
            for k, v in head.state_dict().items():
                ema[k].lerp_(v, max(.005, 1/step))
        if sanity and step == 51:
            if replay is None:
                replay = [x.detach().clone() for x in head.parameters()]
                step = restore("checkpoint.pt", *training)
                epoch = -1
                continue
            drift = max((x-y).abs().max().item() for x,y in zip(replay, head.parameters()))
            report["replay_max_abs"] = drift
            assert drift <= 1e-6
        if step == 1 or step%25 == 0 or step == steps:
            report["losses"].append([step, scalar])
            print("step", step, "loss", scalar, flush=True)
        if sanity and step == 50:
            last = save_step()
            saved = [x.detach().clone() for x in head.parameters()]
            with torch.no_grad():
                for x in head.parameters():
                    x.zero_()
            optimizer.state.clear()
            assert restore("checkpoint.pt", *training) == step
            assert all(torch.equal(a, b) for a,b in zip(saved, head.parameters()))
            assert len(optimizer.state) == len(saved)
            report["restore"] = step
        if pause == step:
            save_step()
            return
        if not sanity and step % size == 0:
            last = save_step()
            val_head.load_state_dict(ema)
            result = validate(val_head, validation, lambda i:features(i, False))
            report["validation"].append(dict(step=step, **result))
            print("validation", step, result, flush=True)
            if result["mean"] > report.get("best_mean", -1):
                torch.save(ema, "best.partial")
                os.replace("best.partial", "best.pt")
                report.update(best_mean=result["mean"], best_step=step,
                              best_sha256=hashlib.sha256(Path("best.pt").read_bytes()).hexdigest())
            last = save_step()
        if time.monotonic()-last > 1500:
            last = save_step()
    if sanity:
        report["overfit"] = scalar < 0.03 and scalar < report["losses"][0][1]*0.02
    save_step()
    print("finished", report, flush=True)
