"""Ensure the comparison panel and audited revisions agree with prepared cases."""
from collections import Counter
import json
from pathlib import Path
from train.baseline import comparison_panel, hypotheses, PROCESSORS, OPENJEV, OPENJEV_REV
from train.predict import variants

registry = {(r["name"],r["revision"]) for r in json.loads(Path("licenses.json").read_bytes())}
assert (OPENJEV,OPENJEV_REV) in registry
assert all(("Qwen/Qwen3.5-"+name,rev) in registry for name,rev in PROCESSORS.items())
with Path("datasets/test-v1/cases.jsonl").open() as f:
    rows = comparison_panel(map(json.loads,f))
expected = dict(massive=220,imet=100,scenes=480,roboarm=63,moderation=1663,fincalc=4000)
expected.update({"routes-"+k:120 for k in ("gui","documents","streams")})
assert Counter(r["source"] for r in rows) == expected
assert len(set(r["case_id"] for r in rows)) == len(rows)
for r in rows:
    for q in r["questions"]:
        if q["primitive"] == "box":
            continue
        if r["source"] == "fincalc":
            assert hypotheses(r,q) == [q["question"]]
        elif q["primitive"] == "choice":
            assert hypotheses(r,dict(q,options=q["options"][::-1])) == hypotheses(r,q)[::-1]
        elif q["primitive"] == "noul":
            assert len(hypotheses(r,q)) == 2
print("Matched baseline panel",len(rows),expected)
