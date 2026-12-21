"""Join the two predictions on exact cases, questions, variants and candidate order."""
from collections import defaultdict
from statistics import mean

from calibrate import distribution, index, winner
from compare_validation import load_predictions
from report_scores import collect_cases,check_rows,score_rows
from resume_data import preflight,read,write,record


def identity(row):
    return row["case_id"],row["question_id"],row["variant"]


def aligned(reference,stream):
    lookup={identity(r):r for r in reference}
    assert len(lookup)==len(reference)
    for r in stream:
        old=lookup.pop(identity(r),None)
        if old is not None:
            assert {k:v for k,v in old.items() if k not in ("logits","readout","attribute")}=={k:v for k,v in r.items() if k not in ("logits","readout","attribute")}
            yield old,r
    assert not lookup


def correct(r):
    return winner(r,distribution(r["logits"]))==index(r)


def matched(key,corrected=False,version="v2"):
    assert version in ("v2","v3")
    assert key in ("0.8B","2B")
    preflight(1_000_000_000)
    p=read("state/progress.json")
    cases=collect_cases(p,key)
    check_rows(cases,"test",True)
    base=[r for rows in cases.values() for r in rows]
    student=p["student_"+version if corrected else "student"]
    if corrected:
        from rescore_motion import corrected as motion_targets
        fixes=motion_targets("test",p)
        count=0
        for row in base:
            item=fixes.get((row["case_id"],row["question_id"]))
            if item is not None:
                assert row["target"]==item[0]
                row["target"]=item[1]
                count+=1
        assert count==840
        check_rows(cases,"test",True,version="v2")
    pairs=list(aligned(base,load_predictions(dict(p,student=student),"joined_test")))
    params=p["metrics"][student["joined_calibration_ref"]]["calibrator"]["parameters"]
    gains=defaultdict(list)
    for old,new in pairs:
        if old["variant"]=="clean":
            change=int(correct(new))-int(correct(old))
            for k in ("domain/"+old["domain"],"source/"+old["source"],"language/"+old["lang"]):
                gains[k+"/"+old["primitive"]].append(change)
    assert sum(len(v) for k,v in gains.items() if k.startswith("domain/"))==15912
    data=dict(ref=p["student"][key+"_ref"],student=student["joined_test_ref"],groups=len(cases),
              delta={k:dict(n=len(v),accuracy=mean(v),wins=v.count(1),losses=v.count(-1),ties=v.count(0))
                     for k,v in gains.items()},
              baseline=score_rows(base,{}),student_calibrated=score_rows([r for _,r in pairs],params))
    prefix=version+"-" if corrected else ""
    path=f"evals/{prefix}matched-{key}-metrics.json"
    write(path,data)
    record(p,[path])
    for name,value in data["delta"].items():
        if name.startswith("domain/"):
            print(name,value)


if __name__=="__main__":
    import sys
    matched(sys.argv[1])
