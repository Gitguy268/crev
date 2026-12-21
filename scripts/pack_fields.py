"""Build disjoint auxiliary inputs without exposing any FinCalc test record to training."""
import base64
from collections import Counter
import hashlib
import io
import json

import numpy as np
from PIL import Image

from public_pools import key,encode
from resume_data import preflight,read,record,ROOT,save,write
from scenes import render,pixels


def financial():
    path=ROOT/"datasets/raw/fincalc-train.jsonl"
    assert hashlib.sha256(path.read_bytes()).hexdigest()=="b61df92dad62d69a0dd78531b5e5f5fc0df031d34d4a15abba89cc20811a9716"
    blocked=set()
    for split in ("train","validation","calibration","test"):
        folder="fit" if split in ("train","validation") else split
        with (ROOT/f"datasets/text-{folder}-v1/{split}.jsonl").open() as f:
            blocked.update(key(row[0]) for row in map(json.loads,f))
        file="student-v2/curriculum.jsonl" if split=="train" else split+"-v2/cases.jsonl"
        with (ROOT/"datasets"/file).open() as f:
            for r in map(json.loads,f):
                blocked.add(key(r["state"]))
                for q in r["questions"]:
                    blocked.add(key(q["question"]))
                    blocked.add(key(r["state"]+"\n"+q["question"]))
    seen=set()
    counts=Counter()
    buffers={k:bytearray() for k in ("train","validation","calibration","holdout")}
    with path.open() as f:
        for r in map(json.loads,f):
            a,b,y=r["premise"],r["hypothesis"],r["label"]
            assert a.strip() and b.strip() and y in (0,1,2)
            keys={key(a),key(b),key(a+"\n"+b)}
            if keys & blocked:
                counts["overlap"]+=1
                continue
            if keys & seen:
                counts["duplicate"]+=1
                continue
            seen.update(keys)
            bucket=int(key(a)[:8],16)%20
            split=("validation","calibration","holdout")[bucket] if bucket<3 else "train"
            counts[split]+=1
            buffers[split].extend(encode([a,b,y]))
    assert sum(counts.values())==40000 and seen.isdisjoint(blocked)
    return buffers,counts


def gui(split):
    buf=bytearray()
    for row in map(json.loads,(ROOT/f"datasets/processed/gui-{split}.jsonl").open()):
        frames,*_,q=render("gui",row["source_id"])
        assert list(map(pixels,frames))==row["frames_sha256"] and q==row["auxiliary"]
        im=frames[-1]
        y=float(np.where(np.all(np.asarray(im)==(18,84,216),axis=2))[0].mean()+.5)/im.height
        im=im.resize((512,512),Image.Resampling.LANCZOS)
        raw=io.BytesIO()
        im.save(raw,format="PNG")
        buf.extend(encode([base64.b64encode(raw.getvalue()).decode(),y,q["target"]]))
    return buf


def pack():
    preflight(400_000_000)
    buffers,counts=financial()
    print(counts,flush=True)
    artifacts=[]
    for suffix,splits in [("fit",["train","validation"]),("calibration",["calibration"]),("holdout",["holdout"])]:
        folder=ROOT/f"datasets/fields-{suffix}-v3"
        preflight(200_000_000)
        folder.mkdir(exist_ok=True)
        checks={}
        def add(name,blob):
            save(folder/name,blob)
            checks[name]=hashlib.sha256(blob).hexdigest()
        for split in splits:
            add("financial-"+split+".jsonl",buffers[split])
            if split!="holdout":
                add("gui-"+split+".jsonl",gui(split))
        for name in ("NOTICE","LICENSE","licenses.json"):
            add(name,(ROOT/name).read_bytes())
        write(folder/"fields.json",checks)
        write(folder/"dataset-metadata.json",dict(id="lucasvandeweerd/veldiq-"+folder.name,
              title=f"Veldiq Fields {suffix.title()} V3",licenses=[dict(name="other")],
              description="FinCalc-NLI training subset and generated interface data. MIT. Attribution in NOTICE."))
        assert {f.name for f in folder.iterdir()}==set(checks)|{"fields.json","dataset-metadata.json"}
        artifacts.append((folder/"fields.json").relative_to(ROOT))
    write("datasets/hashes/fields.json",dict(official_train=40000,counts=counts,overlap_retained=0))
    p=read("state/progress.json")
    p["data"]["fields"]=counts
    record(p,[*artifacts,"datasets/hashes/fields.json","datasets/raw/fincalc-train.jsonl","datasets/hashes/raw.json"])


if __name__=="__main__":
    pack()
