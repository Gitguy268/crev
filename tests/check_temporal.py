"""Confirm intervention coverage and verify the original binary stream replay guard."""
from collections import Counter
import json
from audit_v3 import paired_accuracy
from compare_validation import load_predictions
from report_temporal import overlay
from resume_data import ROOT,read,job_key
from submit_student import bundle
from train.binding import query_codes

cfg=read("configs/v3-temporal-05b.json")["config"]
assert job_key(cfg)=="temporal"
blob=bundle(cfg,cfg["stop_s"])
assert b".generate(" not in blob and blob.index(b"nvidia-smi")<blob.index(b"import torch")
assert b"def temporal_run(" in blob and b"def bind(" in blob
p=read("state/progress.json")
for split,n in [("validation",60),("calibration",60),("test",480)]:
    path=ROOT/f"datasets/{split}-v2/cases.jsonl"
    affected=[]
    with path.open() as f:
        for record in map(json.loads,f):
            for j,q in enumerate(record["questions"]):
                if q["primitive"]=="noul" and query_codes(q) and len(record["frames_sha256"])>=3:
                    affected.append((record["case_id"],j))
    rows=[r for r in load_predictions(dict(p,student=p["student_v2"]),"joined_"+split)
          if r["primitive"]=="noul" and r["domain"]=="streams"]
    assert Counter((r["case_id"],r["question_id"]) for r in rows)==Counter(affected*(4 if split=="test" else 1))
    updates=[(r["case_id"],r["question_id"],r["variant"],r["logits"][1],r["logits"][1]) for r in rows]
    assert len(rows)==n and overlay(rows,updates)==0
    try:
        overlay(rows,updates+[updates[0]])
    except AssertionError:
        pass
    else:
        raise AssertionError("Accepted duplicate updates")
for w,l,pr in [(0,0,1),(3,0,.125),(1,2,.875),(2,2,.6875)]:
    assert paired_accuracy([dict(n=5,wins=w,losses=l)])["p"]==pr
print("Verified coverage and original binary replay on the complete v2 sequence.")
