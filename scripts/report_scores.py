"""Audit prediction coverage against the inputs and score the original and attacked variants."""
from collections import Counter, defaultdict
import json
from statistics import mean

from compare_validation import load_predictions
from metrics import summarize, paired
from resume_data import ROOT, preflight, read, record, write


def collect_cases(p,key):
    cases=defaultdict(list)
    unique=set()
    for r in load_predictions(p,key):
        ident=r["case_id"],r["question_id"],r["variant"]
        assert ident not in unique
        unique.add(ident)
        cases[r["case_id"]].append(r)
    return cases


def check_rows(cases,split,baseline,version="v1"):
    seen=set()
    with (ROOT/f"datasets/{split}-{version}/cases.jsonl").open() as stream:
        for case in map(json.loads,stream):
            cid=case["case_id"]
            if cid not in cases and baseline:
                continue
            assert cid in cases
            seen.add(cid)
            expected=set()
            questions=case["questions"]
            for j,q in enumerate(questions):
                if baseline and q["primitive"]=="box":
                    continue
                expected.add((j,"clean"))
                if split=="test":
                    if q["primitive"]=="choice" and not (baseline and case["source"]=="fincalc"):
                        expected.update((j,name) for name in ("reverse","shuffle1","shuffle2"))
                    if "stress" in case:
                        expected.update((j,name) for name in ("nonsense","image_attack","text_attack"))
            for r in cases[cid]:
                j=r["question_id"]
                expected.remove((j,r["variant"]))
                q=questions[j]
                assert r["split"]==split and r["target"]==q["target"] and r["primitive"]==q["primitive"]
                assert r["domain"]==case["domain"] and r["source"]==case["source"]
                assert r["lang"]==q.get("lang",case["lang"])
                if "labels" in r:
                    original=q.get("options",q.get("levels"))
                    assert sorted(r["labels"])==sorted(original)
                    if r["variant"]=="clean":
                        assert r["labels"]==original
            assert not expected
    assert seen==set(cases)


def score_rows(rows,params):
    groups=defaultdict(list)
    stress=defaultdict(list)
    for r in rows:
        kind,domain,lang=r["primitive"],r["domain"],r["lang"]
        stress[domain].append(r)
        if r["variant"]=="clean":
            names=["all","domain/"+domain,"source/"+r["source"],"language/"+lang,
                   "domain_language/"+domain+"/"+lang]
            if lang!="en":
                names.append("language/non-en")
            if "category" in r:
                names.append("moderation/"+r["category"])
            if r["source"]=="scenes":
                names.append("stress/clean/"+domain)
            for name in names:
                groups[name+"/"+kind].append(r)
        elif r["variant"] in {"image_attack","text_attack","nonsense"}:
            groups[f'stress/{r["variant"]}/{domain}/{kind}'].append(r)
    summary={}
    for name,group in groups.items():
        scores=summarize(group,params)
        scores["uniform_accuracy"]=mean(1/len(r["logits"]) for r in group)
        summary[name]=scores
    drops={}
    for name,v in summary.items():
        if name.startswith("stress/") and not name.startswith("stress/clean/"):
            _,attack,domain,kind=name.split("/")
            clean=summary[f"stress/clean/{domain}/{kind}"]
            assert clean["n"]==v["n"]
            drops[name]={m:clean[m]-v[m] for m in ("accuracy","miou") if m in v}
    return dict(metrics=summary,drops=drops,paired={k:paired(v,params) for k,v in stress.items()})


def report(key):
    if key not in {"joined_calibration","joined_test","0.8B","2B"}:
        raise ValueError("Unexpected report key")
    preflight(1_000_000_000)
    p=read("state/progress.json")
    baseline=key in {"0.8B","2B"}
    split="calibration" if key.endswith("calibration") else "test"
    cases=collect_cases(p,key)
    check_rows(cases,split,baseline)
    rows=[r for group in cases.values() for r in group]
    if not baseline:
        ref=p["student"]["joined_calibration_ref"]
        assert p["metrics"][ref]["parent"]==p["metrics"][p["student"][key+"_ref"]]["parent"]
        params=p["metrics"][ref]["calibrator"]["parameters"]
    data=dict(ref=p["student"][key+"_ref"],split=split,cases=len(cases),variants=Counter(r["variant"] for r in rows))
    data["raw"]=score_rows(rows,{})
    if not baseline:
        data["calibrated"]=score_rows(rows,params)
    path=f"evals/{key}-metrics.json"
    write(path,data)
    record(p,[path])
    for name,scores in data["raw"]["metrics"].items():
        if name.startswith("domain/"):
            print(name,scores["n"],round(scores["accuracy"],4),round(scores["ece"],4),
                  round(data["calibrated"]["metrics"][name]["ece"],4) if not baseline else "-")
    return data


if __name__=="__main__":
    import sys
    report(sys.argv[1])
