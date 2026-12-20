"""Train the auxiliary region branch before joint decision evaluation."""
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

from train.fit import snapshot, restore
from train.regions import RegionReader, region_loss, region_iou


def load_regions(folder,split,hashes):
    path = folder / ("regions-"+split+".jsonl")
    with path.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==hashes[path.name]
    n = 5200 if split=="train" else 360
    images = torch.empty(n,512,512,3,dtype=torch.uint8)
    targets = torch.full((n,5,11),-1.)
    domains = []
    with path.open("rb") as stream:
        for i,(domain,b64,items) in enumerate(map(json.loads,stream)):
            im = Image.open(io.BytesIO(base64.b64decode(b64,validate=True)))
            images[i].copy_(torch.from_numpy(np.array(im)))
            domains.append(domain)
            for j,(*box,code) in enumerate(items):
                targets[i,j] = torch.tensor(box + list(map(int,code)) + [10]*(6-len(code)))
    assert len(domains)==n
    return images, targets, domains


def region_batch(data,idx):
    images,targets,_=data
    pixels=images.index_select(0,idx).cuda().permute(0,3,1,2).float().div_(127.5).sub_(1)
    return pixels,targets.index_select(0,idx).cuda()


def region_matches(objectness, chars, digits):
    n,k=objectness.shape
    q=digits.size(1)
    scores = chars.log_softmax(-1)[:,None].expand(-1,q,-1,-1,-1)
    indices = digits[:,:,None,:,None].expand(-1,-1,k,-1,-1)
    return scores.gather(-1,indices).squeeze(-1).sum(-1)+F.logsigmoid(objectness)[:,None]


@torch.inference_mode()
def region_validation(net,data):
    results = []
    for idx in torch.arange(len(data[0])).split(24):
        pixels,y = region_batch(data,idx)
        obj,boxes,highlight,chars = net(pixels)
        mask = y[...,4]>=0
        matches = region_matches(obj,chars,y[...,5:].long().clamp_min(0))
        pick = matches.argmax(-1)
        pred = boxes.gather(1,pick[...,None].expand(-1,-1,4))
        overlap = region_iou(pred,y[...,:4])*mask
        labels = chars.argmax(-1).gather(1,pick[...,None].expand(-1,-1,6))
        exact = (labels==y[...,5:]).all(-1) & mask
        selected = (matches+F.logsigmoid(highlight[:,None])).amax(-1).masked_fill(~mask,-1e9).argmax(-1)
        results.append(torch.stack([overlap.sum(-1)/mask.sum(-1),
                      (overlap>=.5).sum(-1)/mask.sum(-1),exact.sum(-1)/mask.sum(-1),
                      (selected==y[...,4].argmax(1)).float()],1).cpu())
    values = torch.cat(results)
    stats={}
    for domain in sorted(set(data[2])):
        v = values[[d==domain for d in data[2]]].mean(0)
        stats[domain]=dict(zip(("query_iou","acc50","exact","highlight"),v.tolist()))
    return dict(mean=values.mean().item(),domains=stats)


def region_run(config,start,versions,devices,stop_s,parent):
    assert versions == config["versions"]
    torch.set_num_threads(2)
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    path, = Path("/kaggle/input").rglob("regions.json")
    assert hashlib.sha256(path.read_bytes()).hexdigest()==config["manifest"]
    hashes=json.loads(path.read_bytes())
    train=load_regions(path.parent,"train",hashes)
    val=load_regions(path.parent,"validation",hashes)
    batch=config["batch"]
    size=len(train[0])//batch
    assert size*batch==len(train[0])
    steps=size*config["epochs"]
    def make_net():
        return RegionReader().to(device="cuda",memory_format=torch.channels_last)
    net=make_net()
    params=sum(p.numel() for p in net.parameters())
    assert params == config["parameters"]
    report=dict(devices=devices,versions=versions,parameters=params,steps=steps,losses=[],validation=[],
                manifest=config["manifest"],skipped_updates=0)
    def update(net,optimizer,scaler,inputs):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):
            value=region_loss(net,*inputs)
        if not torch.isfinite(value):
            raise FloatingPointError("Non-finite region loss")
        scaler.scale(value).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        before=scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        return value.item(),before<=scaler.get_scale()
    if parent is None:
        probe=make_net()
        opt=torch.optim.AdamW(probe.parameters(),lr=.002)
        scaler=torch.amp.GradScaler("cuda",init_scale=512)
        inputs=region_batch(train,torch.tensor([0,1000,2000,3000]))
        for i in range(300):
            value,ok=update(probe,opt,scaler,inputs)
            if i==0:
                report["initial_sanity"]=value
            if (i+1)%50==0:
                print("probe",i+1,value,flush=True)
        report["final_sanity"]=value
        assert ok and value < .20 and value < report["initial_sanity"]*.02
        del probe,opt,inputs
    optimizer=torch.optim.AdamW(net.parameters(),lr=config["lr"],weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=config["lr"]*.05)
    scaler=torch.amp.GradScaler("cuda",init_scale=512)
    ema={k:x.clone() for k,x in net.state_dict().items()}
    training=net,optimizer,scheduler,scaler,ema,config
    step=0
    if parent:
        file,=Path("/kaggle/input").rglob("checkpoint.pt")
        assert hashlib.sha256(file.read_bytes()).hexdigest()==parent["sha256"]
        step=restore(file,*training)
        assert step==parent["step"]
    report["start_step"]=step
    val_net=make_net().eval()
    def commit():
        torch.save(snapshot(step,*training),"checkpoint.partial")
        os.replace("checkpoint.partial","checkpoint.pt")
        report.update(step=step,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),
                      checkpoint=hashlib.sha256(Path("checkpoint.pt").read_bytes()).hexdigest())
        Path("runtime.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        return time.monotonic()
    last=start
    epoch=-1
    while step<steps:
        if time.monotonic()-start>=stop_s:
            commit()
            return
        if epoch!=step//size:
            epoch=step//size
            order=torch.randperm(len(train[0]),generator=torch.Generator().manual_seed(config["seed"]+epoch))
        idx=order[step%size*batch:(step%size+1)*batch]
        value,ok=update(net,optimizer,scaler,region_batch(train,idx))
        if not ok:
            report["skipped_updates"]+=1
            assert report["skipped_updates"]<100
            continue
        step+=1
        scheduler.step()
        with torch.no_grad():
            for key,x in net.state_dict().items():
                if x.is_floating_point():
                    ema[key].lerp_(x,max(.02,1/step))
                else:
                    ema[key].copy_(x)
        if step%size==0:
            val_net.load_state_dict(ema)
            result=region_validation(val_net,val)
            report["validation"].append(dict(step=step,**result))
            report["losses"].append([step,value])
            print("epoch",epoch+1,"loss",value,"validation",result,flush=True)
            if result["mean"]>report.get("best_mean",-1):
                torch.save(ema,"best.pt")
                report.update(best_mean=result["mean"],best_step=step,
                              best_sha256=hashlib.sha256(Path("best.pt").read_bytes()).hexdigest())
            last=commit()
        if time.monotonic()-last>1500:
            last=commit()
    print("verified",step,report["seconds"],flush=True)
