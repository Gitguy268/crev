"""Train two supervised heads. Validation uses row centers only for crop diagnostics."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from train.fields import FieldHead,financial_state,financial_input,ACTIONS
from train.fit import snapshot,restore


def field_rows(root,manifest_hash,filename):
    manifest,=root.rglob("fields.json")
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==manifest_hash
    path=manifest.parent/filename
    with path.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==json.loads(manifest.read_bytes())[filename]
    with path.open() as f:
        yield from map(json.loads,f)


def field_data(root,digest,split):
    financial=list(field_rows(root,digest,f"financial-{split}.jsonl"))
    x=torch.tensor([financial_input(financial_state(a),b) for a,b,y in financial],device="cuda")
    truth=torch.tensor([y for a,b,y in financial],device="cuda")
    images,ys,actions=[],[],[]
    for data,y,label in field_rows(root,digest,f"gui-{split}.jsonl"):
        with Image.open(io.BytesIO(base64.b64decode(data,validate=True))) as im:
            assert im.size==(512,512) and im.mode=="RGB"
            images.append(torch.from_numpy(np.array(im)))
        ys.append(y)
        actions.append(ACTIONS.index(label))
    images=torch.stack(images).permute(0,3,1,2).cuda().float().div_(127.5).sub_(1)
    return x,truth,images,torch.tensor(ys,device="cuda"),torch.tensor(actions,device="cuda")


def fields_run(config,start,versions,devices,stop_s,parent):
    assert versions==config["versions"]
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    root=Path("/kaggle/input")
    x,t,images,y,actions=field_data(root,config["manifest"],"train")
    vx,vt,vi,vy,va=field_data(root,config["manifest"],"validation")
    assert (len(x),len(vx),len(y),len(vy))==(33859,1973,1000,60)
    model=FieldHead().cuda()
    evaluator=FieldHead().eval().cuda()
    params=sum(p.numel() for p in model.parameters())
    assert params==config["parameters"]
    optimizer=torch.optim.AdamW(model.parameters(),lr=config["lr"])
    batches=len(x)//config["batch"]
    assert batches*config["batch"]==len(x)
    steps=config["epochs"]*batches
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00005)
    scaler=torch.amp.GradScaler("cuda",enabled=False)
    ema={k:x.clone() for k,x in model.state_dict().items()}
    training=model,optimizer,scheduler,scaler,ema,config
    step=0
    if parent:
        file,=root.rglob("checkpoint.pt")
        assert hashlib.sha256(file.read_bytes()).hexdigest()==parent["sha256"]
        step=restore(file,*training)
        assert step==parent["step"] and step%batches==0
    report=dict(devices=devices,versions=versions,parameters=params,steps=steps,start_step=step,losses=[],
                validation=[],manifest=config["manifest"],samples=len(x),gui=len(y),parent=parent)
    for epoch in range(step//batches,config["epochs"]):
        gui=torch.cat([torch.randperm(len(y),device="cuda") for _ in range(2)])
        assert len(gui)>=batches*40
        for i,idx in enumerate(torch.randperm(len(x),device="cuda").split(config["batch"])):
            optimizer.zero_grad(set_to_none=True)
            j=gui[i*40:i*40+40]
            strip=model.strips(images[j],y[j]+(torch.rand_like(y[j])-.5)*.02)
            value=F.cross_entropy(model.finance(x[idx]),t[idx])+F.cross_entropy(model.action(strip),actions[j])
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
            z=evaluator.finance(vx)
            a=evaluator.action(evaluator.strips(vi,vy))
            nll=(F.cross_entropy(z,vt)+F.cross_entropy(a,va)).item()/2
            assert np.isfinite(nll)
            metrics=dict(finance=(z.argmax(1)==vt).float().mean().item(),
                         crop=(a.argmax(1)==va).float().mean().item())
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
        if epoch==0:
            assert restore("checkpoint.pt",*training)==step
        print("field validation",step,metrics,flush=True)
        if report["seconds"]>=stop_s:
            return
