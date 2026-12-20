"""Freeze a conservative choice calibration comparison before opening any test predictions."""
from collections import defaultdict
from calibrate import index, temperature
from metrics import summarize
from compare_validation import load_predictions
from resume_data import read,record,write


def proposal(calibration,validation):
    groups=defaultdict(list)
    for expected,rows in [("calibration",calibration),("validation",validation)]:
        for r in rows:
            if r["split"]!=expected or r["variant"]!="clean":
                raise ValueError("Only clean calibration and validation records are eligible")
            if r["primitive"]=="choice":
                groups[expected,len(r["logits"])].append(r)
    accepted={}
    review={}
    for n in sorted({k for split,k in groups if split=="calibration"}):
        train=groups["calibration",n]
        check=groups["validation",n]
        if n==1 or not check:
            continue
        t=temperature([(r["logits"],index(r)) for r in train])
        candidate={"choice":dict(temperature=t)}
        passed=True
        details={}
        for name,rows in [("calibration",train),("validation",check)]:
            raw=summarize(rows,{})
            fitted=summarize(rows,candidate)
            differences={k:fitted[k]-raw[k] for k in ("ece","nll","brier")}
            passed &= all(d<=0 for d in differences.values())
            details[name]=dict(n=len(rows),differences=differences)
        if passed:
            accepted[str(n)]=candidate["choice"]
        review[str(n)]=dict(temperature=t,accepted=passed,**details)
    return dict(by_choice_count=accepted),review


if __name__=="__main__":
    p=read("state/progress.json")
    c=list(load_predictions(p,"joined_calibration"))
    v=list(load_predictions(p,"joined_validation"))
    assert not {r["case_id"] for r in c}.intersection(r["case_id"] for r in v)
    params,review=proposal(c,v)
    scores={}
    for split,rows in [("calibration",c),("validation",v)]:
        for domain in ["all","general","gui","documents","streams"]:
            group=[r for r in rows if r["primitive"]=="choice" and (domain=="all" or r["domain"]==domain)]
            for label,config in [("raw",{}),("conditional",params)]:
                m=summarize(group,config)
                scores[split+"/"+domain+"/"+label]={k:m[k] for k in ("n","ece","nll","brier")}
    path="evals/choice_calibration.json"
    output=dict(parameters=params,review=review,scores=scores,
                calibration=p["student"]["joined_calibration_ref"],validation=p["student"]["joined_validation_ref"])
    write(path,output)
    record(p,[path])
    print(params)
    for k,data in scores.items():
        if "/all/" in k:
            print(k,data)
