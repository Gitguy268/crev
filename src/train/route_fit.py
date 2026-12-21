"""Train only on structured choice requests from the private student pack."""
import hashlib
import json
import os
from pathlib import Path
import random
import time
import torch
from torch.nn import functional as F
from train.fit import snapshot
from train.route import RouteHead,route_inputs


def route_rows(root,config,split):
    train=split=="train"
    manifest,=root.rglob("inputs.json" if train else "validation.json")
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==config["manifest" if train else "validation"]
    name="curriculum.jsonl" if train else "cases.jsonl"
    path=manifest.parent/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads(manifest.read_bytes())[name]
    with path.open() as f:
        for r in map(json.loads,f):
            if r["frames_sha256"]:
                continue
            for q in r["questions"]:
                x=route_inputs(r["state"],q)
                if x is not None:
                    assert r["source_id"].startswith("routes/") and len(x)<=5
                    yield r["source_id"],r["domain"],x,q["options"].index(q["target"])


def route_batch(rows,device):
    x=torch.zeros(len(rows),5,403,device=device)
    valid=torch.zeros(len(rows),5,device=device,dtype=torch.bool)
    for i,(_,_,features,_) in enumerate(rows):
        x[i,:len(features)]=torch.tensor(features,device=device)
        valid[i,:len(features)]=True
    y=torch.tensor([r[3] for r in rows],device=device)
    return x,valid,y


def route_run(config,start,versions,devices,stop_s):
    assert versions==config["versions"]
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    root=Path("/kaggle/input")
    train,dev=[list(route_rows(root,config,s)) for s in ("train","validation")]
    assert len(train)==2183 and {r[0] for r in train}.isdisjoint(r[0] for r in dev)
    x,valid,y=route_batch(train,"cuda")
    val,mask,target=route_batch(dev,"cuda")
    model=RouteHead().cuda()
    evaluator=RouteHead().eval().cuda()
    params=sum(p.numel() for p in model.parameters())
    assert params==config["parameters"]
    optimizer=torch.optim.AdamW(model.parameters(),lr=config["lr"])
    steps=config["epochs"]*(len(x)//config["batch"])
    assert len(x)%config["batch"]==0
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00005)
    scaler=torch.amp.GradScaler("cuda",enabled=False)
    ema={k:x.clone() for k,x in model.state_dict().items()}
    training=model,optimizer,scheduler,scaler,ema,config
    report=dict(devices=devices,versions=versions,parameters=params,steps=steps,start_step=0,losses=[],
                validation=[],manifest=config["manifest"],samples=len(x))
    step=0
    for epoch in range(config["epochs"]):
        for idx in torch.randperm(len(x),device="cuda").split(config["batch"]):
            optimizer.zero_grad(set_to_none=True)
            z=model(x[idx],valid[idx])
            value=F.cross_entropy(z,y[idx])
            assert torch.isfinite(value)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step+=1
            with torch.no_grad():
                for key,v in model.state_dict().items():
                    ema[key].lerp_(v,max(.04,1/step))
        evaluator.load_state_dict(ema)
        with torch.no_grad():
            scores=evaluator(val,mask)
            reverse=evaluator(val.flip(1),mask.flip(1)).flip(1)
            assert torch.allclose(scores,reverse,atol=1e-5)
            correct=(scores.argmax(1)==target).float()
            metrics={}
            for domain in ("gui","documents","streams"):
                subset=[i for i,r in enumerate(dev) if r[1]==domain]
                assert subset
                metrics[domain]=correct[subset].mean().item()
            nll=F.cross_entropy(scores,target).item()
        report["validation"].append(dict(step=step,mean=-nll,accuracy=metrics))
        report["losses"].append([step,value.item()])
        if -nll>report.get("best_mean",-float("inf")):
            torch.save(ema,"best.pt")
            report.update(best_mean=-nll,best_step=step,best_sha256=hashlib.sha256(Path("best.pt").read_bytes()).hexdigest())
        torch.save(snapshot(step,*training),"checkpoint.partial")
        os.replace("checkpoint.partial","checkpoint.pt")
        report.update(step=step,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),
                      checkpoint=hashlib.sha256(Path("checkpoint.pt").read_bytes()).hexdigest())
        Path("runtime.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        if report["seconds"]>=stop_s:
            return
    print("routing",step,metrics,flush=True)
