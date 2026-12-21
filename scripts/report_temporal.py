"""Reconcile temporal predictions with every affected original binary request."""
import json
import math
from pathlib import Path

from calibrate import temperature,index
from compare_validation import load_predictions
from report_scores import score_rows
from resume_data import ROOT,read,write,record,command,preflight


def overlay(rows,updates):
    changes={(k,j,v):(a,b) for k,j,v,a,b in updates}
    assert len(changes)==len(updates)
    peak=0.
    for r in rows:
        key=r["case_id"],r["question_id"],r["variant"]
        if r["domain"]=="streams" and r["primitive"]=="noul":
            old,new=changes.pop(key)
            assert math.isfinite(old) and math.isfinite(new) and r["logits"][0]==0.
            peak=max(peak,abs(old-r["logits"][1]))
            r["logits"]=[0.,new]
    assert not changes and peak<1e-4
    return peak


def collect_temporal(p,ledger,job,ref,config,name,v):
    student=p["student_v3"]
    folder=Path("evals")/f"{name}-v{v}"
    preflight(200_000_000)
    (ROOT/folder).mkdir(exist_ok=True)
    file=folder/"runtime.json"
    if not (ROOT/file).is_file():
        command("kaggle","kernels","output",ref,"-q","-p",str(folder),"--file-pattern",r"^runtime\.json$")
    data=read(file)
    assert data["devices"]==["Tesla T4","Tesla T4"] and data["versions"]==config["versions"]
    assert data["parameters"]==1325361 and 0<data["seconds"]<job["limit_s"]
    assert data["parent"]==p["metrics"][student["joined_test_ref"]]["parent"]
    params=json.loads(json.dumps(p["metrics"][student["joined_calibration_ref"]]["calibrator"]["parameters"]))
    results=dict(ref=ref,original=student["joined_test_ref"],splits={})
    updates=data.pop("rows")
    assert set(updates)==({"validation"} if data.get("regression") else {"validation","calibration","test"})
    for split,n in [("validation",60),("calibration",60),("test",480)]:
        rows=[r for r in load_predictions(dict(p,student=student),"joined_"+split) if r["primitive"]=="noul"]
        assert len(updates[split])==n
        peak=overlay(rows,updates[split])
        if split=="calibration":
            items=[(r["logits"],index(r)) for r in rows if r["readout"]=="vision"]
            assert len(items)==240 and all(r["split"]=="calibration" and r["variant"]=="clean" for r in rows)
            params["routes"]["vision/noul"]["temperature"]=max(.90,min(1.1,temperature(items)))
        values={}
        for label,par in [("raw",{}),("calibrated",params)]:
            if split=="validation" and label=="calibrated":
                continue
            values[label]=score_rows(rows,par)
        results["splits"][split]=dict(replay_max_abs=peak,**values)
        if split=="validation":
            passed=values["raw"]["metrics"]["domain/streams/noul"]["accuracy"]==1
            assert passed!=bool(data.get("regression"))
            if not passed:
                break
    results["parameters"]=params
    path="evals/temporal-study.json"
    write(path,results)
    job.update(actual_gpu_h=data["seconds"]/3600,actual_basis="Script wall time on T4 pair, excluding provisioning and teardown")
    write("state/quota_ledger.json",ledger)
    student.update(temporal="REJECTED" if data.get("regression") else "COMPLETE",temporal_ref=ref)
    p["metrics"][ref]=data
    p["active_kaggle_runs"].remove(ref)
    record(p,[file,path,"state/quota_ledger.json"])
    print("Temporal study",student["temporal"])
