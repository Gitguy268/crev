"""Evaluate the frozen option-count proposal without adjusting it on test predictions."""
import hashlib
from collections import defaultdict

from compare_validation import load_predictions
from metrics import summarize
from resume_data import ROOT,read,record,write


def run():
    p=read("state/progress.json")
    path="evals/choice_calibration.json"
    assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==p["artifacts"][path]["sha256"]
    study=read(path)
    assert study["calibration"]==p["student"]["joined_calibration_ref"]
    assert study["validation"]==p["student"]["joined_validation_ref"]
    assert p["student"]["joined_test"]=="COMPLETE"
    reference=p["metrics"][study["calibration"]]
    groups=defaultdict(list)
    for r in load_predictions(p,"joined_test"):
        if r["primitive"]=="choice" and r["variant"]=="clean":
            assert r["split"]=="test"
            for key in ["all","domain/"+r["domain"],"language/"+r["lang"],"source/"+r["source"]]:
                groups[key].append(r)
    assert len(groups["all"])==39060
    result={}
    for key,rows in groups.items():
        scores={}
        for name,params in [("raw",{}),("global",reference["calibrator"]["parameters"]),
                            ("conditional",study["parameters"])]:
            measures=summarize(rows,params)
            scores[name]={k:measures[k] for k in ("accuracy","ece","brier","nll","n")}
        result[key]=scores
    report="evals/choice-study-metrics.json"
    write(report,result)
    record(p,[report])
    print(result["all"])


if __name__=="__main__":
    run()
