"""Evaluate the isolated visual readout that changes between v3 and the temporal study."""
import json
import hashlib
import time
import io
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from train.fit import read_inputs
from train.predict import variants
from train.regions import RegionReader
from train.binding import RegionBinding,bind,query_codes
from calibrate import temperature


@torch.inference_mode()
def temporal_run(config,start,versions,devices,stop_s,parent):
    assert versions==config["versions"] and devices==["Tesla T4","Tesla T4"]
    root=Path("/kaggle/input")
    files={hashlib.sha256(f.read_bytes()).hexdigest():f for f in root.rglob("best.pt")}
    reader,router=RegionReader(),RegionBinding()
    for module,branch in [(reader,"region_branch"),(router,"binding_branch")]:
        file=files[parent[branch]["sha256"]]
        module.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
        module.eval().cuda()
    parameters=sum(p.numel() for m in (reader,router) for p in m.parameters())
    assert parameters==1325361
    report=dict(versions=versions,devices=devices,parameters=parameters,parent=parent,rows={})
    for split,n in [("validation",60),("calibration",60),("test",480)]:
        rows,media=read_inputs(root,config["manifests"][split],split)
        out=[]
        for row in rows:
            if len(row["frames_sha256"])<3:
                continue
            for variant,_,keys,questions in variants(row):
                if variant in ("reverse","shuffle1","shuffle2"):
                    continue
                chosen=[j for j,q in enumerate(questions) if q["primitive"]=="noul" and query_codes(q)]
                if not chosen:
                    continue
                frames=[]
                for k in keys:
                    with Image.open(io.BytesIO(media[k])) as image:
                        frames.append(np.array(image.convert("RGB").resize((512,512),Image.Resampling.LANCZOS)))
                overview=torch.from_numpy(np.stack(frames)).permute(0,3,1,2).cuda().float().div_(127.5).sub_(1)
                detections=reader(overview)
                old=bind(router,detections,questions,[None]*len(questions))
                new=bind(router,detections,questions,[None]*len(questions),temporal=True)
                for j in chosen:
                    out.append([row["case_id"],j,variant,old[j]["logits"][1],new[j]["logits"][1]])
        assert len(out)==n and time.monotonic()-start<stop_s
        report["rows"][split]=out
        if split=="validation":
            truth={r["case_id"]:r["questions"] for r in rows}
            if any((z>=0)!=truth[k][j]["target"] for k,j,_,_,z in out):
                report["regression"]=True
                break
        del rows,media
        print("temporal",split,len(out),flush=True)
    report.update(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    Path("runtime.json").write_text(json.dumps(report,allow_nan=False))
