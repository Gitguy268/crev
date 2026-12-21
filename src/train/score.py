"""Evaluate the hash-verified EMA model on one held-out split."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import time

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
import torch
from transformers import SmolVLMModel

from train.fit import read_inputs
from train.readouts import TextReadouts,NLI,NLI_REV
from train.text_fit import TextHead,TEXT_BASE,TEXT_REV
from train.route import RouteHead
from train.model import BASE, REVISION, DecisionHead
from train.predict import predict_case
from train.regions import RegionReader
from train.binding import RegionBinding
from calibrate import calibrate


def score(config, start, versions, devices, stop_s, parent):
    assert versions == config["versions"] and devices == ["Tesla T4", "Tesla T4"]
    root = Path("/kaggle/input")
    split = config["split"]
    rows, media = read_inputs(root, config["manifest"], split)
    assert len(rows) == config["groups"]
    if "baseline" in config:
        rows = comparison_panel(rows)
        assert len(rows) == config["panel"]
        baseline = Baseline(config["baseline"])
        total = sum(p.numel() for p in baseline.model.parameters())
        def predict(row):
            return baseline.predict(row,media)
    else:
        files_by_hash={hashlib.sha256(file.read_bytes()).hexdigest():file for file in root.rglob("best.pt")}
        def load_module(module,source):
            file=files_by_hash[source["sha256"]]
            module.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
            return module.eval().cuda()
        head=load_module(DecisionHead(),parent)
        reader=router=None
        if config.get("joined"):
            reader=load_module(RegionReader(),parent["region_branch"])
            router=load_module(RegionBinding(),parent["binding_branch"])
        tokenfile = hf_hub_download(BASE, "tokenizer.json", revision=REVISION)
        assert hashlib.sha256(Path(tokenfile).read_bytes()).hexdigest() == config["vocab_sha256"]
        tokenizer = Tokenizer.from_file(tokenfile)
        backbone = SmolVLMModel.from_pretrained(BASE,revision=REVISION,dtype=torch.float16,
            trust_remote_code=False,use_safetensors=True,attn_implementation="sdpa").eval().cuda()
        total = sum(p.numel() for m in (backbone,head) for p in m.parameters())
        if reader is not None:
            total+=sum(p.numel() for m in (reader,router) for p in m.parameters())
        specialists=None
        if config.get("specialists"):
            assert config["bases"]==[[TEXT_BASE,TEXT_REV],[NLI,NLI_REV]]
            text_head=load_module(TextHead(),parent["text_branch"])
            route_head=load_module(RouteHead(),parent["route_branch"])
            specialists=TextReadouts(text_head,route_head,config)
            total+=sum(p.numel() for m in specialists.modules for p in m.parameters())
        assert total == config.get("parameters",460994498)
        def predict(row):
            return predict_case(backbone,tokenizer,head,row,media,reader,router,specialists)
    counts, files = Counter(), {}
    report = dict(versions=versions,devices=devices,parameters=total,split=split,parent=parent,
                  manifest=config["manifest"],counts=counts,files=files)
    if config.get("nli"):
        report["nli_probe"]=specialists.probe()
        print("NLI probe",report["nli_probe"],flush=True)
    def commit(n):
        report.update(completed_groups=n,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
        Path("runtime.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        print("verified groups", n, report["seconds"], flush=True)
    offset = config.get("offset",0)
    assert 0 <= offset < len(rows)
    while offset < len(rows):
        if time.monotonic()-start >= stop_s:
            commit(offset)
            return
        path = Path(f"{split}-{offset:06d}.jsonl.gz")
        end = min(offset+config.get("shard",250),len(rows))
        with gzip.open(path,"wt",encoding="utf-8",compresslevel=2) as f:
            for row in rows[offset:end]:
                for r in predict(row):
                    counts[r["variant"]] += 1
                    f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        offset = end
        commit(offset)
    if not config.get("offset"):
        assert counts["clean"] == config["clean"]
        if split == "calibration":
            path = Path("calibration.jsonl")
            with path.open("wb") as out:
                for name in sorted(files):
                    with gzip.open(name,"rb") as f:
                        out.write(f.read())
            report["calibrator"] = calibrate(path,config.get("frozen"))
            path.unlink()
    commit(offset)
