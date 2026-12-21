"""Audit v1 predictions against corrected labels while preserving the original decisions."""
import hashlib
import json
from collections import Counter

from compare_validation import load_predictions
from metrics import summarize,paired
from resume_data import ROOT,read,write,save,record


def corrected(split,p):
    folder=ROOT/f"datasets/{split}-v2"
    assert hashlib.sha256((folder/(split+".json")).read_bytes()).hexdigest()==p["artifacts"][f"datasets/{split}-v2/{split}.json"]["sha256"]
    assert hashlib.sha256((folder/"cases.jsonl").read_bytes()).hexdigest()==read(folder/(split+".json"))["cases.jsonl"]
    fixes={}
    with (ROOT/f"datasets/{split}-v1/cases.jsonl").open() as a,(folder/"cases.jsonl").open() as b:
        for x,y in zip(map(json.loads,a),map(json.loads,b),strict=True):
            for j,(q,r) in enumerate(zip(x["questions"],y["questions"],strict=True)):
                if q==r:
                    continue
                assert y["domain"]=="streams" and y["source"]=="scenes"
                assert set(q["options"])=={q["target"],r["target"]}=={"left","right"}
                fixes[y["case_id"],j]=q["target"],r["target"]
                q["target"]=r["target"]
            assert x==y
    assert len(fixes)==(120 if split=="test" else 60)
    return fixes


def rescore():
    p=read("state/progress.json")
    data={}
    lines=["# Motion label correction","",
        "In the original stream scenes a negative horizontal displacement was labeled right and a positive displacement was labeled left. All 1,240 primary scene groups and 40 training variants were affected. The corrected generator uses the change in the rectangle position. The verifier locates the blue pixels in all three frames independently. The v2 packs preserve the original images, split membership, options and questions.","",
        "The original training run used 1,040 reversed targets. It is disqualified. These are diagnostic rescored results from immutable prediction shards with the original temperatures. They cannot validate a corrected training run. The two comparison models never trained on these labels. Their predictions remain usable after correcting the ground truth.","",
        "| Run | Split | Motion items | Original motion accuracy | Corrected motion accuracy | Corrected stream choice accuracy |",
        "|---|---|---:|---:|---:|---:|"]
    for key in ("joined_validation","joined_calibration","joined_test","0.8B","2B"):
        if p["student"].get(key)!="COMPLETE":
            continue
        ref=p["student"][key+"_ref"]
        split=p["metrics"][ref]["split"]
        fixes=corrected(split,p)
        params=p["metrics"][p["student"]["joined_calibration_ref"]]["calibrator"]["parameters"] if key.startswith("joined") else {}
        old,rows,motion=[],[],[]
        counts=Counter()
        for r in load_predictions(p,key):
            if r["domain"]!="streams" or r["primitive"]!="choice":
                continue
            ident=r["case_id"],r["question_id"]
            if ident in fixes:
                expected,new=fixes[ident]
                assert r["target"]==expected
                counts[r["variant"]]+=1
                if r["variant"]=="clean":
                    old.append(r)
                r=dict(r,target=new)
                if r["variant"]=="clean":
                    motion.append(r)
            rows.append(r)
        assert counts["clean"]==len(fixes)
        assert len(counts)==(7 if split=="test" else 1) and set(counts.values())=={len(fixes)}
        raw=summarize(old,params)["accuracy"]
        current=summarize(motion,params)
        assert abs(raw+current["accuracy"]-1)<1e-10
        clean=[r for r in rows if r["variant"]=="clean"]
        group=summarize(clean,params)
        result=dict(ref=ref,changed=counts,original_motion_accuracy=raw,corrected_motion=current,
                    corrected_stream_choices=group,raw_stream_choices=summarize(clean,{}),paired=paired(rows,params))
        data[key]=result
        lines.append(f'| {key} | {split} | {len(motion)} | {raw:.2%} | {current["accuracy"]:.2%} | {group["accuracy"]:.2%} |')
    lines.extend(["","[Detailed corrected metrics](../evals/motion_corrected.json) include stress and reorder results. The historical aggregates for choice, any affected domain and any pooled language metrics that include motion are superseded. Only motion labels were changed. Per-language MASSIVE, Civil Comments, text-only routing, numeric grounding and all non-choice metrics are unaffected."])
    save("docs/MOTION.md",("\n".join(lines)+"\n").encode())
    write("evals/motion_corrected.json",data)
    p=read("state/progress.json")
    p["metrics"]["motion_audit"]["rescored"]=list(data)
    record(p,["docs/MOTION.md","evals/motion_corrected.json"])


if __name__=="__main__":
    rescore()
