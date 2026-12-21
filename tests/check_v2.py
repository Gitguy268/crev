"""Verify the recovery DAG before submitting corrected jobs."""
from resume_data import ROOT,read,job_key
from submit_student import submit
from watch_student import advance_corrected

p=read("state/progress.json")
assert p["metrics"]["motion_audit"]["student_v1"]=="QUARANTINED"
assert p["student_v2"]["binding_branch"]==p["student"]["binding_branch"]
assert read("configs/v2-start-05b.json")["config"]==read("configs/v2-train-05b.json")["config"]
for name in ("sanity","start","train","route","joined-validation","joined-calibration","joined-test"):
    stem=f"v2-{name}-05b"
    submit(stem,False)
    meta=read(f"state/{stem}/kernel-metadata.json")
    assert meta["is_private"] and meta["enable_gpu"] and meta["machine_shape"]=="NvidiaTeslaT4"
    assert all(name.endswith("-v2") for name in meta["dataset_sources"])
    source=(ROOT/f"state/{stem}/student.py").read_text()
    assert source.index("nvidia-smi")<source.index("import torch")
    assert ".generate(" not in source and "from train." not in source
assert advance_corrected({"student_v2":{"overfit":"FAILED"}}) is False
print("Verified isolated v2 datasets, startup checks and overfit failure stop.")

from train.readouts import nli_layout,text_plan
from train.binding import motion_code
from calibrate import fit,settings
from compare_validation import load_predictions

ids,pos,owners,cls=nli_layout([10,11],[[12],[13,14]],1,2)
assert ids==[10,11,2,1,12,2,1,13,14,2] and pos==[1,2,3,0,4,5,0,4,5,6]
assert owners==[0,0,0,1,1,1,2,2,2,2] and cls==[3,6]
assert motion_code(dict(primitive="choice",question="Which way is vehicle 302 moving?",options=["left","right"]))==[[3,0,2,10,10,10]]
assert motion_code(dict(primitive="choice",question="Where is 302?",options=["left","right"])) is None
cfg=read("configs/v2-joined-validation-05b.json")["config"]
plan=text_plan("Test",[dict(primitive="choice",question="Goal?",options=cfg["intents"][::-1]),
        dict(primitive="choice",question="A claim",options=["neutral","contradiction","entailment"]),
        dict(primitive="noul",question="Does this contain hate?"),
        dict(primitive="noul",question="Does this contain hate?",criteria={"true":"a","false":"b"})],cfg)
assert plan=={0:("intent",list(reversed(range(60)))),1:("nli",[1,2,0]),2:("proxy",5)}
rows=[dict(r,readout="intent" if r["source"]=="massive" else "vision")
      for r in load_predictions(p,"joined_calibration")]
params=fit(rows,cfg["frozen"])
assert params["routes"]["intent/choice"]["temperature"]==cfg["frozen"]["intent"]
assert params["routes"]["vision/noul"]["temperature"]==1.
assert settings(dict(primitive="noul",readout="general"),params)=={}
assert cfg["parameters"]==462319859+118001731+66955779+53313<=650000000
print("Verified question isolation, order alignment, routing and separate temperatures.")

from train.score import intent_batch
import json

for split,n in [("validation",220),("calibration",660),("test",32201)]:
    rows=list(map(json.loads,(ROOT/f"datasets/{split}-v2/cases.jsonl").open()))
    assert sum(intent_batch([row],cfg) for row in rows)==n
    assert all(intent_batch([row],cfg)==(row["source"]=="massive") for row in rows)
    assert not intent_batch(rows[:32],cfg)
    assert sum(len(rows[i::2]) for i in (0,1))==len(rows)
    assert abs(len(rows[0::2])-len(rows[1::2]))<=1
print("Verified dispatch and partition sizes on all v2 requests.")
