"""Validate and align paired teacher readouts before mixing any with ground truth."""
import hashlib
import json
from collections import defaultdict
from statistics import mean

from pack_challenge import challenges
from scenes import encode
from storage import ROOT, save

folder = ROOT / "datasets/teacher"
challenge = (folder / "challenge/challenge.jsonl").read_bytes()
assert hashlib.sha256(challenge).hexdigest() in ("540e56061ea908cbd354aa363d170b71bdf8825eb7a78d0291b5a150635185e5",
    "4e454b293c0e197fb95f0a63c8c5e3a895f81218e3fd49371a26058163d60222")
results = list(map(json.loads, (folder / "challenge1/soft.jsonl").read_bytes().splitlines()))
assert len(results) == 640
expected = {}
for row, _ in challenges():
    for q in row["questions"]:
        expected[row["source_id"], q["task"]] = q
assert len(expected) == len(results)
stats = defaultdict(list)
out = bytearray()
for r in results:
    q = expected.pop((r["id"], r["task"]))
    opts = q.get("options", ["no", "yes"])
    target = q["target"] if q["primitive"] == "noul" else opts.index(q["target"])
    assert r["options"] == opts and r["primitive"] == q["primitive"]
    if r["id"].startswith("v1/streams/") and r["task"]=="auxiliary" and r["target"]!=target:
        # The original run logged the reversed target after computing both blind scores.
        assert r["target"]==1-target and set(opts)=={"left","right"}
        r["target"]=target
    assert r["target"]==target
    assert r["revision"] == "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    a, b, p = r["first"], r["reverse"], r["probabilities"]
    for dist in [a, b, p]:
        assert len(dist) == len(opts) and all(0 <= v <= 1 for v in dist) and abs(sum(dist)-1) < 1e-5
    assert max(abs((x+y)/2-z) for x,y,z in zip(a,b,p)) < 1e-6
    drift = sum(abs(x-y) for x,y in zip(a,b))
    assert abs(r["order_l1"]-drift) < 1e-6
    if r["task"] == "uncertain":
        assert 0.3 <= target <= 0.7
        error = abs(target-p[1])
        accept = error <= 0.10
    else:
        error = int(p.index(max(p)) != int(target))
        accept = not error and p[int(target)] > 0.5
    r["accepted"] = accept and drift <= 0.1
    stats[r["task"]].append((error, drift, r["accepted"]))
    if r["accepted"]:
        out.extend(encode(r))
assert not expected
report = {task: dict(n=len(rows), accepted=sum(x[2] for x in rows),
                     mean_order_l1=mean(x[1] for x in rows),
                     **{("mae" if task == "uncertain" else "error_rate"): mean(x[0] for x in rows)})
          for task, rows in stats.items()}
assert all(x["n"] == 160 for x in report.values())
save(folder / "challenge1/accepted.jsonl", out)
save("logs/challenge_quality.json", encode(report))
print(report)
