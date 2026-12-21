"""Fit temperatures on separate calibration rows. Score against individual votes and majority labels."""
import hashlib
import json
from pathlib import Path

import numpy as np

from metrics import auc
from resume_data import command,preflight,read,record,ROOT,write


def probabilities(z):
    shifted=z-z.max(axis=1,keepdims=True)
    exp=np.exp(shifted)
    return exp/exp.sum(axis=1,keepdims=True)


def fit_temperature(z,targets,split):
    if split!="calibration":
        raise ValueError("Temperature fitting requires the calibration split")
    assert z.shape==targets.shape and np.allclose(targets.sum(1),1) and np.isfinite(z).all()
    if (z==z[:,:1]).all():
        return 1.
    lo,hi=.25,4.
    for _ in range(36):
        beta=(lo+hi)/2
        if ((probabilities(z*beta)-targets)*z).sum()>0:
            hi=beta
        else:
            lo=beta
    return 2/(lo+hi)


def measure(z,y,t):
    p=probabilities(z/t)
    truth,pick=y.argmax(1),p.argmax(1)
    if p.shape[1]==2:
        conf,observed=p[:,1],y[:,1]
        brier=((conf-observed)**2+observed*(1-observed)).mean()
        ranking=auc(zip(conf.tolist(),truth.tolist()))
    else:
        conf,observed=p.max(1),(truth==pick).astype(float)
        brier=((p-y)**2).sum(1).mean()
        ranking=auc(zip(p.ravel().tolist(),y.ravel().astype(int).tolist()))
    classes=np.union1d(truth,pick)
    f1=np.mean([2*((truth==c)&(pick==c)).sum()/((truth==c).sum()+(pick==c).sum()) for c in classes])
    bins=np.minimum((conf*15).astype(int),14)
    ece=np.abs(np.bincount(bins,weights=conf-observed)).sum()/len(z)
    return dict(n=len(z),accuracy=float((truth==pick).mean()),macro_f1=float(f1),auroc=ranking,
                ece=float(ece),brier=float(brier),nll=float(-(y*np.log(p.clip(1e-30))).sum(1).mean()))


def summarize_text(split,config,scores,params):
    folder=ROOT/f"datasets/text-{split}-v1"
    assert hashlib.sha256((folder/"text.json").read_bytes()).hexdigest()==config["manifest"]
    info=read(folder/"text.json")
    assert all(info[k]==read("datasets/text-fit-v1/text.json")[k] for k in ("intents","attributes"))
    file=folder/(split+".jsonl")
    assert hashlib.sha256(file.read_bytes()).hexdigest()==info["files"][file.name]
    with file.open() as f:
        rows=[(lang,y) for _,lang,y in map(json.loads,f)]
    assert len(rows)==config["groups"] and scores.shape==(len(rows),67) and np.isfinite(scores).all()
    intent=np.array([type(y)==int for _,y in rows])
    langs=np.array([l for l,y in rows if type(y)==int])
    z=scores[intent,:60].astype(float)
    y=np.eye(60)[[label for _,label in rows if type(label)==int]]
    civil=np.array([label for _,label in rows if type(label)==list])
    summary={}
    def evaluate(key,logits,target):
        if split=="calibration":
            params[key]=fit_temperature(logits,target,split)
        summary[key]=dict(raw=measure(logits,target,1.),calibrated=measure(logits,target,params[key]))
    evaluate("intent",z,y)
    for lang in sorted(set(langs)) + ["non-en"]:
        mask=langs!= "en" if lang=="non-en" else langs==lang
        summary["intent/"+lang]=dict(raw=measure(z[mask],y[mask],1.),
                                     calibrated=measure(z[mask],y[mask],params["intent"]))
    for i,attr in enumerate(info["attributes"]):
        label=civil[:,i]
        evaluate(attr,np.column_stack([np.zeros(len(label)),scores[~intent,60+i]]),
                 np.column_stack([1-label,label]))
    return dict(temperatures=params,metrics=summary)


def collect_text(p,ledger,job,ref,config,name,v):
    split=config["text_eval"]
    preflight(150_000_000)
    folder=Path("evals")/f"{name}-v{v}"
    (ROOT/folder).mkdir(exist_ok=True)
    runtime,logits=folder/"runtime.json",folder/"logits.npy"
    if not all((ROOT/path).exists() for path in (runtime,logits)):
        command("kaggle","kernels","output",ref,"-q","-p",str(folder),
                "--file-pattern",r"^(runtime\.json|logits\.npy)$")
    data=read(runtime)
    assert data["devices"]==["Tesla T4","Tesla T4"] and data["versions"]==config["versions"]
    assert data["split"]==split and data["manifest"]==config["manifest"]
    assert data["groups"]==config["groups"] and data["parameters"]==config["parameters"]
    assert 0<data["seconds"]<job["limit_s"]
    assert hashlib.sha256((ROOT/logits).read_bytes()).hexdigest()==data["sha256"]
    branch=p["student"]["text_branch"]
    assert data["parent"]["sha256"]==p["artifacts"][branch["best"]]["sha256"]
    params={}
    if split=="test":
        fit_path="evals/text_calibration-metrics.json"
        assert hashlib.sha256((ROOT/fit_path).read_bytes()).hexdigest()==p["artifacts"][fit_path]["sha256"]
        fit=read(fit_path)
        assert fit["parent"]==data["parent"] and fit["split"]=="calibration"
        params=fit["temperatures"]
    report=summarize_text(split,config,np.load(ROOT/logits,allow_pickle=False),params)
    report.update(ref=ref,split=split,parent=data["parent"])
    path=f"evals/text_{split}-metrics.json"
    write(path,report)
    p["student"]["text_"+split]="COMPLETE"
    p["student"]["text_"+split+"_ref"]=ref
    p["metrics"][ref]=data
    p["active_kaggle_runs"].remove(ref)
    job.update(actual_gpu_h=data["seconds"]/3600,
               actual_basis="Script wall time on T4 pair, excluding provisioning and teardown")
    write("state/quota_ledger.json",ledger)
    record(p,[runtime,logits,path,"state/quota_ledger.json"])
    print(split,report["metrics"]["intent"],report["metrics"]["toxicity"])
