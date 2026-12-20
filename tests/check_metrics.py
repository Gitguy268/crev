"""Cross-check scoring against real teacher results and closed-form edge cases."""
import math
import json
from pathlib import Path
from calibrate import decide, fit, temperature
from metrics import auc, iou, paired, reliability, summarize


assert auc([(1,0),(1,1)]) == .5
assert auc([(0,0),(.5,0),(.5,1),(1,1)]) == .875
assert auc([(0,0)]) is None
assert reliability([(0,0),(1,1)])["ece"] == 0
assert math.isclose(temperature([([0.,math.log(3)],int(i<3)) for i in range(4)]),1.,abs_tol=1e-8)
rect = dict(top=0,left=0,right=.5,bottom=.5)
assert iou(rect,rect) == 1.
assert iou(rect,dict(rect,left=.5,right=1.)) == 0.
assert iou(rect,dict(rect,right=1.)) == .5
path = Path("datasets/teacher/pilot1/soft.jsonl")
rows = []
for r in map(json.loads,path.read_bytes().splitlines()):
    k = r["primitive"]
    labels = r["options"] if k == "choice" else list(map(int,r["options"])) if k == "score" else [False,True]
    rows.append(dict(split="train",case_id=r["id"],question_id=k,variant="clean",primitive=k,labels=labels,
                     logits=[math.log(max(p,1e-30)) for p in r["probabilities"]],target=labels[r["target"]]))
try:
    fit(rows)
except ValueError as exc:
    assert "calibration" in str(exc)
else:
    raise AssertionError("Training predictions accepted for calibration")
report = json.loads(Path("logs/quality.json").read_bytes())
for kind in ("noul","choice","score"):
    sample = [r for r in rows if r["primitive"] == kind]
    m = summarize(sample,{})
    truth = report[kind]
    assert m["n"] == truth["n"] and m["accuracy"] == truth["correct"]/m["n"]
    assert abs(m["nll"]-truth["nll"]) < 1e-6
    assert abs(m["brier"]*(2 if kind == "noul" else 1)-truth["brier"]) < 1e-6
    if kind == "choice":
        rev = [dict(r,variant="reverse",labels=r["labels"][::-1],logits=r["logits"][::-1]) for r in sample]
        check = paired(sample+rev,{})["reverse"]
        assert check["flip_rate"] == 0 and check["mean_l1"] < 1e-12
    if kind == "noul":
        assert set(decide(sample[0],{})) == {"p"}
print("384 pilot predictions agree with independent scoring. Calibration rejects train records.")
