"""Reconcile private pilot with actual training images and pin the accepted KL subset."""
import base64
import hashlib
import io
import json
import math
import random
import re
from collections import Counter
from statistics import mean

from PIL import Image
from scenes import DOMAINS, encode, pixels, render
from storage import ROOT, save

base = ROOT / "datasets/teacher"
data = (base / "pilot/pilot.jsonl").read_bytes()
assert hashlib.sha256(data).hexdigest() == "36d9bb475343c580317d4a647c63da1d5a8d99d87524f3b76f7eae2aa35c6b59"
rows = {r["source_id"]: r for r in map(json.loads, data.splitlines())}
assert Counter(r["domain"] for r in rows.values()) == dict.fromkeys(DOMAINS, 32)
actual = list(map(json.loads, (base / "pilot1/soft.jsonl").read_bytes().splitlines()))
assert len(actual) == 384
review = set(random.Random(20261220).sample(range(len(actual)), 100))
seen, accepted, audit = set(), bytearray(), bytearray()
for i, r in enumerate(actual):
    group, p = r["id"], r["primitive"]
    item = rows[group]
    assert "/train/" in group and (group, p) not in seen
    seen.add((group, p))
    assert p in {"noul", "choice", "score"}
    q, = [v for v in item["questions"] if v["primitive"] == p]
    opts = q.get("levels", q.get("options", ["no", "yes"]))
    t = int(q["target"]) if p == "noul" else opts.index(q["target"])
    assert r["revision"] == "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    assert r["options"] == opts and r["target"] == t
    probs = r["probabilities"]
    assert len(probs) == len(opts) and all(0 <= v <= 1 for v in probs)
    assert abs(sum(probs)-1) < 1e-5 and 0 <= r["order_l1"] <= 2.00001
    r["correct"] = probs.index(max(probs)) == t
    r["accepted"] = r["correct"] and r["order_l1"] <= 0.1 and probs[t] > 0.5
    if r["accepted"]:
        accepted.extend(encode(r))
    if i in review:
        frames, codes, n, active, *_ = render(item["domain"], group)
        original = [Image.open(io.BytesIO(base64.b64decode(im, validate=True))).convert("RGB")
                    for im in item["images"]]
        assert list(map(pixels, frames)) == list(map(pixels, original)) == item["frames_sha256"]
        if p == "noul":
            code, = re.findall(r"[0-9]{3}", q["question"])
            expected = code in codes[:n]
        elif p == "choice":
            expected = codes[active]
            assert set(opts) == set(codes[:n])
        else:
            expected = n
        assert q["target"] == expected
        audit.extend(encode(dict(**r, question=q["question"], rendered_target=expected)))


def summarize(records):
    return dict(n=len(records), correct=sum(x["correct"] for x in records),
                accepted=sum(x["accepted"] for x in records),
                mean_order_l1=mean(x["order_l1"] for x in records),
                nll=mean(-math.log(max(1e-30, x["probabilities"][x["target"]])) for x in records),
                brier=mean(sum((v-(j == x["target"]))**2 for j, v in enumerate(x["probabilities"]))
                           for x in records))


report = {key: summarize([x for x in actual if key in (x["primitive"], x["id"].split("/")[1], "all")])
          for key in ["all", "choice", "noul", "score", *DOMAINS]}
report["sample"] = summarize(list(map(json.loads, audit.splitlines())))
assert report["sample"]["n"] == 100
save(base / "pilot1/audit100.jsonl", audit)
save(base / "pilot1/accepted.jsonl", accepted)
save("logs/quality.json", (json.dumps(report, indent=2)+"\n").encode())
print(json.dumps(report, indent=2))
