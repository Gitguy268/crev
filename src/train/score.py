"""Evaluate the hash-verified EMA model on one held-out split."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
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
from train.fields import FieldHead,FIN_ORDER
from train.fields_fit import field_rows
from train.model import BASE, REVISION, DecisionHead
from train.predict import predict_case,variants,metadata
from train.readouts import text_plan
from train.text_fit import embed_text
from train.regions import RegionReader
from train.binding import RegionBinding
from calibrate import calibrate


def intent_batch(rows,config):
    """Plan a batch only when every question is a single supervised intent choice."""
    vocab=config["intents"]
    for row in rows:
        if row["frames_sha256"] or "stress" in row or len(row["questions"])!=1:
            return False
        q=row["questions"][0]
        if q["primitive"]!="choice" or q.get("descriptions") or q.get("criteria"):
            return False
        if not all(label in vocab for label in q["options"]):
            return False
    return True


@torch.inference_mode()
def score_lane(device,network,rows,media,config):
    """Use one independent replica per T4. Keep each fan-out on a single device."""
    with torch.cuda.device(device):
        backbone,tokenizer,head,reader,router,specialists=network
        assert backbone.device.index==device
        result=[]
        for start in range(0,len(rows),32):
            batch=rows[start:start+32]
            if not intent_batch(batch,config):
                result.extend(list(predict_case(backbone,tokenizer,head,r,media,reader,router,specialists)) for r in batch)
                continue
            # Re-encode every order. No cached probabilities enter the permutation test.
            requests=[(r,name,state,qs[0]) for r in batch for name,state,_,qs in variants(r)]
            x=embed_text(specialists.tokenizer,specialists.encoder,[item[2] for item in requests])
            z=specialists.head(x)
            assert torch.isfinite(z).all()
            by_id={r["case_id"]:[] for r in batch}
            for (row,name,state,q),logits in zip(requests,z.tolist(),strict=True):
                tag,order=text_plan(state,[q],config)[0]
                assert tag=="intent"
                by_id[row["case_id"]].append(dict(**metadata(row,0,q,name),readout=tag,
                                                 logits=[logits[i] for i in order]))
            result.extend(by_id.values())
        assert len(result)==len(rows)
        return result


def two_devices(rows,offset,end,networks,media,config,report):
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(score_lane,i,networks[i],rows[offset+i:end:2],media,config) for i in range(2)]
        lanes=[f.result() for f in futures]
    for i,groups in enumerate(lanes):
        report["groups_per_gpu"][i]+=len(groups)
    for i,row in enumerate(rows[offset:end]):
        result=lanes[i%2][i//2]
        assert result and all(x["case_id"]==row["case_id"] for x in result)
        yield from result


def verify_replicas(models,rows,media,config):
    probe=rows[:1]+[r for r in rows if intent_batch([r],config)][:16]
    assert len(probe)==17
    a,b=[score_lane(i,models[i],probe[:1],media,config)+score_lane(i,models[i],probe[1:],media,config)
         for i in range(2)]
    peak=0.
    for left,right in zip(a,b,strict=True):
        for x,y in zip(left,right,strict=True):
            assert (x["case_id"],x["question_id"],x["variant"])==(y["case_id"],y["question_id"],y["variant"])
            peak=max(peak,max(abs(l-r) for l,r in zip(x["logits"],y["logits"],strict=True)))
            if "box" in x:
                peak=max(peak,max(abs(x["box"][k]-y["box"][k]) for k in x["box"]))
    assert peak<.01
    return dict(groups=len(probe),max_abs=peak)


def scoring_model(root,config,parent):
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
        fields=load_module(FieldHead(),parent["fields_branch"]) if config.get("fields_eval") else None
        specialists=TextReadouts(text_head,route_head,config,fields)
        total+=sum(p.numel() for m in specialists.modules for p in m.parameters())
    assert total == config.get("parameters",460994498)
    return (backbone,tokenizer,head,reader,router,specialists),total


def score_financial(root,config,specialists):
    split="holdout" if config["split"]=="test" else "calibration"
    source=field_rows(root,config["extra_manifest"],"financial-"+split+".jsonl")
    rows=[]
    for i,(state,claim,y) in enumerate(source):
        q=dict(primitive="choice",question=claim,options=list(FIN_ORDER))
        answer=specialists(state,[q])[0]
        rows.append(dict(**answer,case_id=f"finance/{split}/{i}",question_id=0,labels=q["options"],
                         target=FIN_ORDER[y],split=split,variant="clean",primitive="choice"))
    assert len(rows)==(2017 if split=="holdout" else 2033)
    path=Path("financial.jsonl")
    path.write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in rows))
    return rows,hashlib.sha256(path.read_bytes()).hexdigest()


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
        networks=[]
        for i in range(2 if config.get("specialists") else 1):
            with torch.cuda.device(i):
                model,total=scoring_model(root,config,parent)
                networks.append(model)
                torch.cuda.synchronize()
        backbone,tokenizer,head,reader,router,specialists=networks[0]
        def predict(row):
            return predict_case(backbone,tokenizer,head,row,media,reader,router,specialists)
    counts, files = Counter(), {}
    report = dict(versions=versions,devices=devices,parameters=total,split=split,parent=parent,
                  manifest=config["manifest"],counts=counts,files=files)
    if config.get("specialists"):
        report["groups_per_gpu"]=[0,0]
        report["replica_check"]=verify_replicas(networks,rows,media,config)
    if config.get("nli"):
        report["nli_probe"]=specialists.probe()
        print("NLI probe",report["nli_probe"],flush=True)
    def commit(n):
        report.update(completed_groups=n,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
        if config.get("specialists"):
            report["peak_per_gpu"]=[torch.cuda.max_memory_allocated(i) for i in range(2)]
            report["peak"]=max(report["peak_per_gpu"])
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
            if config.get("specialists"):
                stream=two_devices(rows,offset,end,networks,media,config,report)
            else:
                stream=(r for row in rows[offset:end] for r in predict(row))
            for r in stream:
                counts[r["variant"]] += 1
                f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        offset = end
        commit(offset)
    if not config.get("offset"):
        assert counts["clean"] == config["clean"]
        if "extra_manifest" in config:
            extra,report["financial_sha256"]=score_financial(root,config,specialists)
        if split == "calibration":
            path = Path("calibration.jsonl")
            with path.open("wb") as out:
                for name in sorted(files):
                    with gzip.open(name,"rb") as f:
                        out.write(f.read())
                if config.get("fields_eval"):
                    out.write(Path("financial.jsonl").read_bytes())
            report["calibrator"] = calibrate(path,config.get("frozen"))
            path.unlink()
    commit(offset)
