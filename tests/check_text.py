"""Audit the private text pack, model size and bundled launch without running inference."""
from collections import Counter
import torch

from resume_data import ROOT,read
from public_pools import key
from submit_student import bundle
from train.text_fit import TextHead, text_rows, TEXT_BASE, TEXT_REV

config=read("configs/text-05b.json")["config"]
assert [TEXT_BASE,TEXT_REV]==config["encoder"]
assert any([r["name"],r["revision"]]==config["encoder"] and r["spdx"]=="MIT" for r in read("licenses.json"))
with torch.device("meta"):
    assert sum(p.numel() for p in TextHead().parameters())+117653760==config["parameters"]
assert 400000000<=462319859+config["parameters"]<=650000000
seen=set()
for suffix,splits in [("fit",["train","validation"]),("calibration",["calibration"]),("test",["test"])]:
    path="datasets/text-"+suffix+"-v1"
    digest=read("state/progress.json")["artifacts"][path+"/text.json"]["sha256"]
    if suffix=="fit":
        assert digest==config["manifest"]
    for s,rows in zip(splits,text_rows(ROOT/path,digest,splits),strict=True):
        counts=Counter()
        for text,lang,y in rows:
            h=key(text)
            assert h not in seen
            seen.add(h)
            counts[s+("/civil" if isinstance(y,list) else "/intent/"+lang)]+=1
        assert len(counts)==12
        assert all(read("datasets/hashes/text.json")["counts"][k]==v for k,v in counts.items())
code=bundle(config,config["stop_s"])
assert code.index(b"nvidia-smi")<code.index(b"import torch")<code.index(b"from transformers")
assert code.endswith(b"3600, None)\n") and b"from train." not in code
print("Verified",len(seen),"unique texts across four splits and a total of",462319859+config["parameters"],"parameters")
