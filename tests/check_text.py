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

from report_text import fit_temperature,measure
import numpy as np
from math import log
z=np.array([[0.,2*log(3)]]*4)
y=np.array([[.25,.75]]*4)
t=fit_temperature(z,y,"calibration")
assert abs(t-2.)<1e-8
metrics=measure(z,y,t)
assert metrics["ece"]<1e-8 and abs(metrics["brier"]-.1875)<1e-8
try:
    fit_temperature(z,y,"test")
except ValueError:
    pass
else:
    raise AssertionError("Test leakage")
for split in ["calibration","test"]:
    cfg=read("configs/text-"+split+"-05b.json")["config"]
    code=bundle(cfg,cfg["stop_s"])
    assert code.index(b"nvidia-smi")<code.index(b"from transformers")
    assert b"from train." not in code and b"\nscore_text({" in code and b".generate(" not in code
print("Checked soft vote calibration, test split rejection and both inference bundles.")

from resume_data import job_key
for name,expected in [("train","training"),("joined-test","joined_test"),("text","text"),
                      ("text-calibration","text_calibration"),("text-test","text_test")]:
    assert job_key(read(f"configs/{name}-05b.json")["config"])==expected
assert job_key(read("configs/openjev-2b.json")["config"])=="2B"
