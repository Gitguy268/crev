"""Pre-test sensitivity study. Fit only calibration, screen on validation, reject domain regressions."""
from collections import defaultdict
import hashlib

from calibrate import index,temperature
from compare_validation import load_predictions
from metrics import summarize
from resume_data import ROOT,read,write,record


def bucket(r):
    key=r["readout"]+"/"+r["primitive"]
    if r["primitive"]=="choice":
        key+="/numeric" if all(str(x).isdigit() for x in r["labels"]) else "/"+str(len(r["labels"]))
    return key


def extract(r,params):
    return dict(r,logits=[z/params.get(bucket(r),1.) for z in r["logits"]])


def scores(rows,params):
    result=summarize([extract(r,params) for r in rows],{})
    return {m:result[m] for m in ("ece","brier","nll")}


def propose(data):
    groups=defaultdict(list)
    unique=set()
    for split,rows in data.items():
        for r in rows:
            assert r["split"]==split and split in ("calibration","validation") and r["variant"]=="clean"
            identity=(r["case_id"],r["question_id"])
            assert identity not in unique
            unique.add(identity)
            for k in (bucket(r),"all/"+r["primitive"],"domain/"+r["domain"]+"/"+r["primitive"]):
                groups[split,k].append(r)
    assert set(data)=={"calibration","validation"}
    params={}
    review={}
    for key in sorted({k for split,k in groups if not k.startswith(("all/","domain/"))}):
        rows=groups["calibration",key]
        check=groups["validation",key]
        if min(len(rows),len(check))<50:
            continue
        t=max(.85,min(1.5,temperature([(r["logits"],index(r)) for r in rows])))
        candidate={**params,key:t}
        kind=rows[0]["primitive"]
        domains=sorted({r["domain"] for r in rows+check})
        slices=[key,"all/"+kind]+["domain/"+d+"/"+kind for d in domains]
        fails=[]
        for split in data:
            for name in slices:
                cell=groups[split,name]
                before,after=scores(cell,params),scores(cell,candidate)
                fails.extend(f"{split}/{name}/{m}" for m in before if after[m]>before[m]+1e-12)
        review[key]=dict(temperature=t,n=len(rows),validation=len(check),regressions=fails)
        if not fails:
            params=candidate
    return dict(temperatures=params,review=review)


def study():
    p=read("state/progress.json")
    s=p["student_v2"]
    assert s.get("joined_test") not in {"COMPLETE","VERIFYING"}
    rows={split:list(load_predictions(dict(p,student=s),"joined_"+split)) for split in ("calibration","validation")}
    fit=propose(rows)
    fit.update(validation=s["joined_validation_ref"],calibration=s["joined_calibration_ref"])
    path="evals/v2_candidate_temperatures.json"
    if (ROOT/path).exists():
        assert read(path)==fit
    else:
        write(path,fit)
    p=read("state/progress.json")
    assert p["student_v2"].get("joined_test") not in {"COMPLETE","VERIFYING"}
    record(p,[path])
    print(fit["temperatures"])


def test():
    from report_scores import collect_cases,check_rows,score_rows
    p=read("state/progress.json")
    s=p["student_v2"]
    path="evals/v2_candidate_temperatures.json"
    assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==p["artifacts"][path]["sha256"]
    fit=read(path)
    assert fit["calibration"]==s["joined_calibration_ref"] and fit["validation"]==s["joined_validation_ref"]
    assert p["metrics"][s["joined_test_ref"]]["parent"]==p["metrics"][fit["calibration"]]["parent"]
    cases=collect_cases(dict(p,student=s),"joined_test")
    check_rows(cases,"test",False,version="v2")
    result=score_rows([extract(r,fit["temperatures"]) for g in cases.values() for r in g],{})
    result.update(ref=s["joined_test_ref"],proposal=p["artifacts"][path]["sha256"])
    out="evals/v2-secondary-metrics.json"
    write(out,result)
    record(read("state/progress.json"),[out])


if __name__=="__main__":
    import sys
    assert sys.argv[1:] in (["fit"],["test"])
    (study if sys.argv[1]=="fit" else test)()
