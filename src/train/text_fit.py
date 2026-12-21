"""Supervised text heads for intent labels and seven comment attributes."""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from train.fit import snapshot, restore

TEXT_BASE="intfloat/multilingual-e5-small"
TEXT_REV="614241f622f53c4eeff9890bdc4f31cfecc418b3"


class TextHead(nn.Sequential):
    def __init__(self):
        super().__init__(nn.LayerNorm(384),nn.Linear(384,768),nn.GELU(),
                         nn.Dropout(.15),nn.Linear(768,67))


def text_rows(root,manifest,splits):
    path,=root.rglob("text.json")
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest
    vocab=json.loads(path.read_bytes())
    assert len(set(vocab["intents"]))==60 and len(set(vocab["attributes"]))==7
    assert set(vocab["files"])=={s+".jsonl" for s in splits}
    for split in splits:
        file=path.parent/(split+".jsonl")
        with file.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==vocab["files"][file.name]
        with file.open() as f:
            rows=list(map(json.loads,f))
        assert all(text.strip() and (0<=y<60 if type(y)==int else
                   len(y)==7 and all(0<=v<=1 for v in y)) for text,lang,y in rows)
        yield rows


def text_encoder():
    tokenizer=AutoTokenizer.from_pretrained(TEXT_BASE,revision=TEXT_REV,trust_remote_code=False)
    encoder=AutoModel.from_pretrained(TEXT_BASE,revision=TEXT_REV,use_safetensors=True,
            trust_remote_code=False,dtype=torch.float16,attn_implementation="sdpa").eval().cuda()
    encoder.requires_grad_(False)
    return tokenizer,encoder


@torch.no_grad()
def embed_text(tokenizer,encoder,texts):
    batch=tokenizer(["query: "+s for s in texts],padding=True,truncation=True,
                    max_length=256,return_tensors="pt").to("cuda")
    latent=encoder(**batch).last_hidden_state
    mask=batch.attention_mask.unsqueeze(-1)
    return F.normalize((latent*mask).float().sum(1)/mask.sum(1),dim=-1)


def text_features(rows,tokenizer,encoder):
    order=sorted(range(len(rows)),key=lambda i:len(rows[i][0]))
    x=torch.empty(len(rows),384,device="cuda")
    for start_index in range(0,len(order),128):
        indices=order[start_index:start_index+128]
        x[indices]=embed_text(tokenizer,encoder,[rows[i][0] for i in indices])
    assert torch.isfinite(x).all()
    intent=torch.tensor([y if type(y)==int else -1 for _,_,y in rows],device="cuda")
    civil=torch.tensor([y if type(y)==list else [0.]*7 for _,_,y in rows],device="cuda")
    en=torch.tensor([lang=="en" for _,lang,_ in rows],device="cuda")
    return x,intent,civil,en


def text_loss(scores,y,civil):
    valid=(y>=0).float()
    ce=F.cross_entropy(scores[:,:60].float(),y,ignore_index=-1,reduction="none")
    bce=F.binary_cross_entropy_with_logits(scores[:,60:].float(),civil,reduction="none").mean(1)
    return ce.sum()/valid.sum().clamp_min(1)+4*(bce*(1-valid)).sum()/(1-valid).sum().clamp_min(1)


@torch.no_grad()
def validate_text(net,data):
    x,y,civil,en=data
    scores=net(x)
    assert torch.isfinite(scores).all()
    result={}
    for tag,mask in [("en",en),("non_en",~en)]:
        subset=(y>=0)&mask
        result[tag]=(scores[subset,:60].argmax(1)==y[subset]).float().mean().item()
    logits=scores[y<0,60:]
    target=civil[y<0]
    result["civil_bce"]=F.binary_cross_entropy_with_logits(logits,target).item()
    result["civil_brier"]=(logits.sigmoid()-target).square().mean().item()
    result["mean"]=-text_loss(scores,y,civil).item()
    return result


def text_run(config,start,versions,devices,stop_s,parent):
    assert versions==config["versions"] and config["encoder"]==[TEXT_BASE,TEXT_REV]
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    root=Path("/kaggle/input")
    train,dev=text_rows(root,config["manifest"],["train","validation"])
    assert len(train)==267669 and len(dev)==58469
    tokenizer,encoder=text_encoder()
    head=TextHead().cuda()
    evaluator=TextHead().cuda().eval()
    params=sum(p.numel() for m in (head,encoder) for p in m.parameters())
    assert params==config["parameters"] and params+462319859<=650000000
    batch=config["batch"]
    size=math.ceil(len(train)/batch)
    steps=size*config["epochs"]
    opt=torch.optim.AdamW(head.parameters(),lr=config["lr"])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)
    scaler=torch.amp.GradScaler("cuda",init_scale=512)
    ema={k:x.clone() for k,x in head.state_dict().items()}
    training=head,opt,scheduler,scaler,ema,config
    step=0
    if parent:
        file,=root.rglob("checkpoint.pt")
        assert hashlib.sha256(file.read_bytes()).hexdigest()==parent["sha256"]
        step=restore(file,*training)
        assert step==parent["step"] and step%size==0 and scheduler.last_epoch==step and opt.state
    report=dict(devices=devices,versions=versions,parameters=params,steps=steps,start_step=step,
                losses=[],validation=[],manifest=config["manifest"],parent=parent,skipped_updates=0)
    x,y,civil,_=text_features(train,tokenizer,encoder)
    validation=text_features(dev,tokenizer,encoder)
    report["embedding_s"]=time.monotonic()-start
    print("text features",len(x),report["embedding_s"],flush=True)
    for epoch in range(step//size,config["epochs"]):
        order=torch.randperm(len(x),device="cuda")
        for idx in order.split(batch):
            for attempt in range(10):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.float16):
                    loss_value=text_loss(head(x[idx]),y[idx],civil[idx])
                assert torch.isfinite(loss_value)
                scaler.scale(loss_value).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(head.parameters(),2.)
                before=scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale()>=before:
                    break
                report["skipped_updates"]+=1
            else:
                raise FloatingPointError("Persistent overflow")
            step+=1
            scheduler.step()
            with torch.no_grad():
                for key,v in head.state_dict().items():
                    ema[key].lerp_(v,max(.02,1/step))
        evaluator.load_state_dict(ema)
        result=validate_text(evaluator,validation)
        report["validation"].append(dict(step=step,**result))
        report["losses"].append([step,loss_value.item()])
        if result["mean"]>report.get("best_mean",-math.inf):
            torch.save(ema,"best.pt")
            report.update(best_mean=result["mean"],best_step=step,
                          best_sha256=hashlib.sha256(Path("best.pt").read_bytes()).hexdigest())
        state=snapshot(step,*training)
        state.update(epoch=epoch+1,rows_consumed=(epoch+1)*len(train))
        torch.save(state,"checkpoint.partial")
        os.replace("checkpoint.partial","checkpoint.pt")
        report.update(step=step,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),
                      checkpoint=hashlib.sha256(Path("checkpoint.pt").read_bytes()).hexdigest())
        Path("runtime.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        print("text",step,result,flush=True)
        if report["seconds"]>=stop_s:
            return
