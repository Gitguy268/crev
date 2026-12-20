"""Report per-domain validation deltas and keep the held-out test sealed on regressions."""
from collections import defaultdict
import gzip
import hashlib
import json
from statistics import mean

from metrics import summarize
from resume_data import ROOT,read,write,record


def load_predictions(p,key):
    assert p["student"][key]=="COMPLETE"
    ref=p["student"][key+"_ref"]
    name,version=ref.removeprefix("lucasvandeweerd/veldiq-").split("/")
    run=p["metrics"][ref]
    for filename,digest in sorted(run["files"].items()):
        path=ROOT/f"evals/{name}-v{version}"/filename
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        with gzip.open(path,"rb") as f:
            yield from map(json.loads,f)


def compare():
    p=read("state/progress.json")
    rows=list(load_predictions(p,"joined_validation"))
    assert len(rows)==2051
    truth={}
    for case in map(json.loads,(ROOT/"datasets/validation-v1/cases.jsonl").read_bytes().splitlines()):
        for j,q in enumerate(case["questions"]):
            truth[case["case_id"],j]=q
    groups=defaultdict(list)
    for r in rows:
        q=truth.pop((r["case_id"],r["question_id"]))
        assert r["split"]=="validation" and r["variant"]=="clean" and q["target"]==r["target"]
        assert q["primitive"]==r["primitive"]
        if "labels" in r:
            assert r["labels"]==q.get("options",q.get("levels"))
        groups[r["domain"]+"/"+r["primitive"]].append(r)
    assert not truth
    cells={}
    for k,data in groups.items():
        metrics=summarize(data,{})
        cells[k]=metrics["accuracy"]
        if k.endswith("/box"):
            cells[k[:-3]+"iou"]=metrics["miou"]
    old=p["metrics"]["first_fit"]["selection"]
    assert len(cells)==20 and set(cells)==set(old)
    failed=[]
    summary={}
    for k,v in sorted(cells.items()):
        prior,uniform=old[k]["value"],old[k]["uniform"]
        if v<prior-1e-6 or (uniform is not None and v<=uniform):
            failed.append(k)
        summary[k]=dict(previous=prior,current=v,change=v-prior,uniform=uniform)
        print(k,round(prior,4),round(v,4))
    report=dict(cells=summary,mean=mean(cells.values()),regressed_or_at_chance=failed)
    print("Review",failed)
    path="evals/combined_validation.json"
    write(path,report)
    p["metrics"]["validation_review"]=report
    record(p,[path])
    return report


if __name__=="__main__":
    compare()
