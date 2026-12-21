"""Evaluate the frozen text checkpoint. Targets never enter the encoder or head."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from train.text_fit import TEXT_BASE,TEXT_REV,TextHead,text_rows,text_encoder,embed_text


@torch.inference_mode()
def score_text(config,start,versions,devices,stop_s,parent):
    split=config["text_eval"]
    assert split in ("calibration","test") and config["encoder"]==[TEXT_BASE,TEXT_REV]
    assert versions==config["versions"] and devices==["Tesla T4","Tesla T4"]
    root=Path("/kaggle/input")
    rows,=text_rows(root,config["manifest"],[split])
    assert len(rows)==config["groups"]
    file,=root.rglob("best.pt")
    assert hashlib.sha256(file.read_bytes()).hexdigest()==parent["sha256"]
    tokenizer,encoder=text_encoder()
    head=TextHead()
    head.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
    head.eval().cuda()
    total=sum(p.numel() for m in (head,encoder) for p in m.parameters())
    assert total==config["parameters"]
    order=sorted(range(len(rows)),key=lambda i:len(rows[i][0]))
    logits=np.full((len(rows),67),np.nan,dtype=np.float32)
    for i in range(0,len(order),128):
        assert time.monotonic()-start<stop_s
        idx=order[i:i+128]
        features=embed_text(tokenizer,encoder,[rows[j][0] for j in idx])
        logits[idx]=head(features).cpu().numpy()
    assert np.isfinite(logits).all()
    np.save("logits.npy",logits,allow_pickle=False)
    report=dict(devices=devices,versions=versions,parameters=total,split=split,parent=parent,
                manifest=config["manifest"],groups=len(rows),seconds=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated(),sha256=hashlib.sha256(Path("logits.npy").read_bytes()).hexdigest())
    Path("runtime.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("verified text groups",len(rows),flush=True)
