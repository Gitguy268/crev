"""Audit row linking and permutation equivariance on every fitting and development record."""
from collections import Counter
import torch
from resume_data import ROOT,read,job_key
from submit_student import bundle
from train.route_fit import route_rows
from train.route import RouteHead,route_inputs

cfg=read("configs/route-05b.json")["config"]
assert job_key(cfg)=="route" and b"\nroute_run({" in bundle(cfg,cfg["stop_s"])
with torch.device("meta"):
    assert sum(p.numel() for p in RouteHead().parameters())==cfg["parameters"]
seen=set()
for folder,s in [("student","train"),("validation","validation")]:
    rows=list(route_rows(ROOT/f"datasets/{folder}-v1",cfg,s))
    counts=Counter(r[1] for r in rows)
    print(s,counts)
    assert len(rows)==(2183 if s=="train" else 146)
    assert seen.isdisjoint(r[0] for r in rows)
    seen.update(r[0] for r in rows)
    assert all(len(x)==403 for r in rows for x in r[2])
for state,labels in [("From (4, 17) to (7, 17)",["east","west","north","south"]),
        ("[23] button Fetch\n[7] button Search disabled",["click 7","click 23","none"]),
        ("USD 42.32 and USD 41.98",["low","high","equal"])]:
    q=dict(primitive="choice",question="Select one",options=labels)
    x=route_inputs(state,q)
    assert x and route_inputs(state,dict(q,options=labels[::-1]))==x[::-1]
    assert route_inputs(state,dict(q,descriptions={"none":"other"})) is None
assert route_inputs("unstructured",q) is None
