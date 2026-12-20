"""Report validation selection and in-sample calibration diagnostics, never test scores."""
from collections import defaultdict
import gzip
import hashlib
import json

from resume_data import ROOT,read,record,write
from metrics import summarize


def report():
    p=read("state/progress.json")
    student=p["student"]
    assert student["calibration"]=="COMPLETE"
    ref=student["calibration_ref"]
    stem,version=ref.removeprefix("lucasvandeweerd/veldiq-").split("/")
    folder=ROOT / f"evals/{stem}-v{version}"
    run=read(folder/"runtime.json")
    assert run["parent"]["ref"]==student["last_training"] and run["split"]=="calibration"
    calibration=run["calibrator"]["parameters"]
    train=p["metrics"][student["last_training"]]
    cells=max(train["validation"],key=lambda x:x["mean"])["cells"]
    chance=p["data"]["validation_uniform_expected_accuracy"]
    selection={k:dict(value=v,uniform=chance.get(k)) for k,v in cells.items()}
    groups=defaultdict(list)
    unique=set()
    content=hashlib.sha256()
    for name,digest in sorted(run["files"].items()):
        path=folder/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        with gzip.open(path,"rb") as f:
            for line in f:
                content.update(line)
                r=json.loads(line)
                k=r["case_id"],r["question_id"]
                assert k not in unique and r["split"]=="calibration" and r["variant"]=="clean"
                unique.add(k)
                groups[r["primitive"]].append(r)
                groups[r["domain"]+"/"+r["primitive"]].append(r)
    assert len(unique)==3164 and content.hexdigest()==run["calibrator"]["sha256"]
    metrics={}
    for key,rows in groups.items():
        metrics[key]={}
        for stage,params in [("raw",{}),("fitted",calibration)]:
            summary=summarize(rows,params)
            metrics[key][stage]={k:summary[k] for k in ("n","accuracy","nll","brier","ece","auroc")}
        if "/" not in key:
            print(key,metrics[key])
    result=dict(selection=selection,training=student["last_training"],calibration_ref=ref,
                temperatures=calibration,calibration_fit_only=metrics)
    path="evals/first_fit.json"
    write(path,result)
    p["metrics"]["first_fit"]={"selection":selection,"diagnostics":path}
    record(p,[path])


if __name__=="__main__":
    report()
