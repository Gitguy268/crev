"""Evaluate the second fit with corrected motion labels and compare identical cases."""
from collections import Counter
import math
from compare_validation import load_predictions
from matched import matched
from report_scores import collect_cases,check_rows,score_rows
from resume_data import preflight,read,write,record


def evaluate(split,version="v2"):
    assert version in ("v2","v3")
    preflight(1_000_000_000)
    p=read("state/progress.json")
    student=p["student_"+version]
    key="joined_"+split
    ref=student[key+"_ref"]
    run=p["metrics"][ref]
    cases=collect_cases(dict(p,student=student),key)
    check_rows(cases,split,False,version="v2")
    rows=[r for group in cases.values() for r in group]
    assert all(r["readout"] for r in rows)
    out=dict(ref=ref,split=split,cases=len(cases),parameters=run["parameters"],
             variants=Counter(r["variant"] for r in rows),
             readouts=Counter(r["readout"] for r in rows if r["variant"]=="clean"),
             raw=score_rows(rows,{}))
    failures=[]
    if split=="validation":
        assert len(rows)==2051
        prior=read("evals/combined_validation.json")["cells"]
        corrected=read("evals/motion_corrected.json")["joined_validation"]["corrected_stream_choices"]["accuracy"]
        prior["streams/choice"]["current"]=corrected
        previous="v1" if version=="v2" else "v2"
        if version=="v3":
            prior_v2=read("evals/v2-validation-metrics.json")["validation"]
            for name in prior:
                prior[name]["current"]=prior_v2[name]["v2"]
            assert out["readouts"]["action"]==60
        summary={}
        for name,old in prior.items():
            value=out["raw"]["metrics"]["domain/"+name.replace("/iou","/box")]
            new=value["miou" if name.endswith("/iou") else "accuracy"]
            summary[name]={previous:old["current"],version:new,"delta":new-old["current"]}
            if new<old["current"]-1e-6 or (old["uniform"] is not None and new<=old["uniform"]):
                failures.append(name)
        assert len(summary)==20
        out["validation"]=summary
        if "nli_probe" in run:
            out["nli_probe"]=run["nli_probe"]
            if run["nli_probe"]["correct"]<12:
                failures.append("NLI diagnostic")
        assert out["readouts"]["motion"]==60 and out["readouts"]["intent"]==220
        assert out["readouts"]["route"]==146
    else:
        if version=="v3":
            out["supplemental_finance"]=run["financial_metrics"]
            assert out["readouts"]["action"]==(120 if split=="test" else 60)
            if split=="test":
                prior=read("evals/v2-test-metrics.json")["raw"]["metrics"]
                for name,r in out["raw"]["metrics"].items():
                    if name.startswith("domain/"):
                        for field in ("accuracy","miou"):
                            if field in r and r[field]<prior[name][field]-1e-6:
                                failures.append(name+"/"+field+" vs v2")
        calibration=p["metrics"][student["joined_calibration_ref"]]
        assert calibration["parent"]==run["parent"]
        out["calibrated"]=score_rows(rows,calibration["calibrator"]["parameters"])
        for name,r in out["raw"]["metrics"].items():
            if name.startswith(("domain/","all/")):
                new=out["calibrated"]["metrics"][name]
                failures.extend(name+"/"+m for m in ("ece","brier","nll") if new[m]>r[m]+1e-10)
            assert all(math.isfinite(r[k]) for k in ("accuracy","ece","brier","nll"))
        if split=="test":
            for domain,items in out["calibrated"]["paired"].items():
                for order in ("reverse","shuffle1","shuffle2"):
                    if items[order]["flip_rate"]>=.03:
                        failures.append(domain+"/"+order)
    out["regressions"]=failures
    path=f"evals/{version}-{split}-metrics.json"
    write(path,out)
    p["metrics"]["quality"][version+"_"+split]=dict(ref=ref,regressions=failures,readouts=out["readouts"])
    record(p,[path])
    print("verified",split,out["readouts"],failures,flush=True)
    return out


def evaluate_comparisons(version="v2"):
    for key in ("0.8B","2B"):
        matched(key,corrected=True,version=version)
    p=read("state/progress.json")
    gaps={}
    for key in ("0.8B","2B"):
        changes=read(f"evals/{version}-matched-{key}-metrics.json")["delta"]
        gaps[key]={k:v["accuracy"] for k,v in changes.items() if k.startswith("domain/") and v["accuracy"]<0}
    p["metrics"]["quality"][version+"_baseline_losses"]=gaps
    p["metrics"]["quality"]["combined_reevaluation"]="COMPLETE"
    record(p,[])


if __name__=="__main__":
    import sys
    assert sys.argv[1] in ("validation","calibration","test")
    version=sys.argv[2] if len(sys.argv)>2 else "v2"
    evaluate(sys.argv[1],version)
    if sys.argv[1]=="test":
        evaluate_comparisons(version)
