"""Fit numeric query routing on train-only, code-matched presence pairs."""
from collections import defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from train.fit import read_inputs, snapshot, restore
from train.regions import RegionReader, region_iou
from train.binding import RegionBinding, binding_inputs, evidence


def paired_questions(row):
    binary,selection,score,box,aux=row["questions"]
    assert binary["primitive"]=="noul" and box["primitive"]=="box"
    present,=re.findall("[0-9]+",box["question"])
    options=selection["options"]
    assert present in options
    rng=random.Random("paired-v1/"+row["source_id"])
    negative=rng.choice([present[:-1]+str(d) for d in range(10) if present[:-1]+str(d) not in options])
    return [dict(binary,question=re.sub("[0-9]+",x,binary["question"]),target=on)
            for x,on in [(present,True),(negative,False)]]+[
            box,dict(box,question=re.sub("[0-9]+",negative,box["question"]),target=None),
            selection,aux]


@torch.no_grad()
def binding_data(reader,rows,media,training):
    features,targets,metadata,overlap=[],[],[],[]
    for start in range(0,len(rows),12):
        batch=rows[start:start+12]
        images,spans=[],[]
        for row in batch:
            keys=row["frames_sha256"]
            first=len(images)
            for k in ([keys[0],keys[-1]] if len(keys)>1 else keys):
                image=Image.open(io.BytesIO(media[k])).convert("RGB")
                images.append(np.array(image.resize((512,512),Image.Resampling.LANCZOS)))
            spans.append((first,len(images)))
        pixels=torch.from_numpy(np.stack(images)).cuda().permute(0,3,1,2).float()/127.5-1
        detections=reader(pixels)
        for row,(i,j) in zip(batch,spans,strict=True):
            questions=paired_questions(row) if training else row["questions"]
            codes,text,pointers=binding_inputs(questions)
            visual,rects=evidence(tuple(t[i:j] for t in detections),torch.tensor(codes,device="cuda"))
            packed=torch.cat([visual,torch.tensor(text,device="cuda")],1)
            for qid,lo,hi in pointers:
                q=questions[qid]
                kind=q["primitive"]
                n=hi-lo
                assert 1<=n<=5
                if kind=="box":
                    y=int(q["target"] is not None)
                    if y and not training:
                        target=rects.new_tensor([q["target"][key] for key in ("left","top","right","bottom")])
                        overlap.append((row["domain"],region_iou(rects[lo],target).item()))
                elif kind=="noul":
                    y=int(q["target"])
                else:
                    y=q["options"].index(q["target"])
                features.append(F.pad(packed[lo:hi],(0,0,0,5-n)))
                targets.append([n,y])
                metadata.append((row["domain"],kind,q.get("lang",row["lang"])))
    return torch.stack(features),torch.tensor(targets,device="cuda"),metadata,overlap


def binding_logits(model,x,y):
    logits=model(x[...,:6],x[...,6:])
    binary=torch.cat([torch.zeros_like(logits[:,:1]),logits[:,:1],torch.full_like(logits[:,2:],-1e4)],1)
    multi=logits.masked_fill(torch.arange(5,device=x.device)>=y[:,:1],-1e4)
    return torch.where(y[:,:1]==1,binary,multi)


@torch.no_grad()
def binding_validate(model,data):
    x,y,meta,overlap=data
    hits=(binding_logits(model,x,y).argmax(-1)==y[:,1]).float().tolist()
    groups=defaultdict(list)
    for (domain,kind,lang),hit in zip(meta,hits,strict=True):
        groups[domain+"/"+kind].append(hit)
    for domain,v in overlap:
        groups[domain+"/iou"].append(v)
    assert len(groups)==16 and len(overlap)==240
    cells={k:sum(v)/len(v) for k,v in groups.items()}
    return dict(cells=cells,mean=sum(cells.values())/len(cells))


def binding_run(config,start,versions,devices,stop_s,parent):
    assert versions==config["versions"]
    seed=config["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    root=Path("/kaggle/input")
    file,=root.rglob("best.pt")
    assert hashlib.sha256(file.read_bytes()).hexdigest()==parent["sha256"]
    reader=RegionReader()
    reader.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
    reader.eval().cuda()
    train,media=read_inputs(root,config["manifest"])
    val,held=read_inputs(root,config["validation"],"validation")
    train=[r for r in train if len(r["questions"])==5]
    val=[r for r in val if r["source"]=="scenes"]
    assert len(train)==4000 and len(val)==240 and set(media).isdisjoint(held)
    assert all("/train/" in r["source_id"] for r in train)
    x,y,meta,_=binding_data(reader,train,media,True)
    assert len(meta)==21000
    validation=binding_data(reader,val,held,False)
    model=RegionBinding().cuda()
    evaluator=RegionBinding().cuda().eval()
    params=sum(p.numel() for p in model.parameters())
    assert params==config["parameters"]
    optimizer=torch.optim.AdamW(model.parameters(),lr=config["lr"])
    batch=config["batch"]
    assert len(x)%batch==0
    size=len(x)//batch
    steps=config["epochs"]*size
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.0001)
    scaler=torch.amp.GradScaler("cuda",init_scale=512)
    ema={k:x.clone() for k,x in model.state_dict().items()}
    training=model,optimizer,scheduler,scaler,ema,config
    report=dict(devices=devices,versions=versions,parameters=params,steps=steps,start_step=0,losses=[],validation=[],
                manifest=config["manifest"],parent=parent,skipped_updates=0)
    step=0
    for epoch in range(config["epochs"]):
        order=torch.randperm(len(x),device="cuda")
        for idx in order.split(batch):
            for attempt in range(10):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.float16):
                    logits=binding_logits(model,x[idx],y[idx])
                    value=F.cross_entropy(logits,y[idx,1])
                assert torch.isfinite(value)
                scaler.scale(value).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                before=scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale()>=before:
                    break
                report["skipped_updates"]+=1
            else:
                raise FloatingPointError("Persistent overflow")
            step+=1
            scheduler.step()
            with torch.no_grad():
                for key,v in model.state_dict().items():
                    ema[key].lerp_(v,max(.03,1/step))
        evaluator.load_state_dict(ema)
        result=binding_validate(evaluator,validation)
        report["validation"].append(dict(step=step,**result))
        report["losses"].append([step,value.item()])
        if result["mean"]>report.get("best_mean",-1):
            torch.save(ema,"best.pt")
            report.update(best_mean=result["mean"],best_step=step,
                          best_sha256=hashlib.sha256(Path("best.pt").read_bytes()).hexdigest())
        torch.save(snapshot(step,*training),"checkpoint.partial")
        os.replace("checkpoint.partial","checkpoint.pt")
        report.update(step=step,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),
                      checkpoint=hashlib.sha256(Path("checkpoint.pt").read_bytes()).hexdigest())
        Path("runtime.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        print("binding",step,result["mean"],flush=True)
        if report["seconds"]>stop_s:
            return
