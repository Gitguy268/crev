"""Metrics for raw and calibrated predictions with exact option alignment."""
from collections import Counter, defaultdict
from itertools import groupby
import math
from statistics import mean

from calibrate import decide, distribution, index, winner


def auc(pairs):
    neg = pos = credit = 0
    for _, tied in groupby(sorted(pairs), key=lambda x:x[0]):
        labels = [y for _,y in tied]
        hits = sum(labels)
        misses = len(labels)-hits
        credit += hits*(neg+misses/2)
        neg += misses
        pos += hits
    return credit/(neg*pos) if pos and neg else None


def reliability(pairs, n_bins=15):
    bins = [[0,0.,0] for _ in range(n_bins)]
    for p,y in pairs:
        assert 0 <= p <= 1 and y in (0,1)
        b = bins[min(int(n_bins*p),n_bins-1)]
        b[0] += 1
        b[1] += p
        b[2] += y
    return dict(ece=sum(abs(s-k) for n,s,k in bins)/len(pairs),
                bins=[dict(n=n,p=s/n if n else None,observed=k/n if n else None) for n,s,k in bins])


def iou(a,b):
    def area(rect):
        return max(0.,rect["right"]-rect["left"])*max(0.,rect["bottom"]-rect["top"])
    for r in (a,b):
        assert 0 <= r["left"] <= r["right"] <= 1 and 0 <= r["top"] <= r["bottom"] <= 1
    intersection = area({k:(max if k in ("left","top") else min)(a[k],b[k]) for k in ("left","top","right","bottom")})
    return intersection / max(1e-12,area(a)+area(b)-intersection)


def summarize(rows, params):
    kind, = {r["primitive"] for r in rows}
    binary = kind in {"noul","box"}
    hits = 0
    totals, predicted, correct = Counter(), Counter(), Counter()
    pairs, conf, ranking, overlaps, maes, nll, brier = [], [], [], [], [], [], []
    for r in rows:
        labels = r.get("labels", [False,True])
        probs = distribution(r["logits"],params.get(kind,{}).get("temperature",1.))
        y, pick = index(r), winner(r,probs)
        totals[labels[y]] += 1
        predicted[labels[pick]] += 1
        hit = int(pick == y)
        hits += hit
        correct[labels[y]] += hit
        nll.append(-math.log(max(1e-30,probs[y])))
        if binary:
            pairs.append((probs[1],y))
            ranking.append(pairs[-1])
            brier.append((probs[1]-y)**2)
        else:
            pairs.append((max(probs),hit))
            conf.append((decide(r,params)["confidence"],hit))
            ranking.extend((p,int(j==y)) for j,p in enumerate(probs))
            brier.append(sum((p-(j==y))**2 for j,p in enumerate(probs)))
        if kind == "box" and y:
            overlaps.append(iou(r["box"],r["target"]))
        if kind == "score":
            maes.append(abs(sum(p*l for p,l in zip(probs,labels)) - labels[y]))
    classes = totals.keys() | predicted.keys()
    metrics = dict(n=len(rows),accuracy=hits/len(rows),auroc=auc(ranking),
                   macro_f1=mean(2*correct[k]/(totals[k]+predicted[k]) for k in classes),
                   nll=mean(nll),brier=mean(brier),**reliability(pairs))
    if conf:
        metrics["confidence"] = reliability(conf)
    if maes:
        metrics["mae"] = mean(maes)
    if overlaps:
        metrics.update(miou=mean(overlaps),present=len(overlaps),
                       acc50=mean(x>=.5 for x in overlaps),acc75=mean(x>=.75 for x in overlaps))
    return metrics


def paired(rows, params):
    groups = defaultdict(dict)
    for r in rows:
        if r["primitive"] != "choice":
            continue
        group = groups[r["case_id"],r["question_id"]]
        assert r["variant"] not in group
        group[r["variant"]] = r
    results = defaultdict(list)
    for g in groups.values():
        original = g.pop("clean")
        a = decide(original, params)
        ref = dict(zip(a["labels"],a["probabilities"],strict=True))
        for variant,r in g.items():
            b = decide(r,params)
            probs = dict(zip(b["labels"],b["probabilities"],strict=True))
            assert ref.keys() == probs.keys() and r["target"] == original["target"]
            results[variant].append((a["label"] != b["label"],sum(abs(ref[k]-probs[k]) for k in ref),
                                     int(a["label"]==r["target"])-int(b["label"]==r["target"])))
    return {k:dict(n=len(v),flip_rate=mean(x[0] for x in v),mean_l1=mean(x[1] for x in v),
                   accuracy_drop=mean(x[2] for x in v)) for k,v in results.items()}


def evaluate(rows, params):
    groups = defaultdict(list)
    for r in rows:
        assert r["split"] == "test"
        if r["variant"] != "clean":
            continue
        domain, kind, lang = r["domain"], r["primitive"], r["lang"]
        for key in ["all","domain/"+domain,"language/"+lang,"source/"+r["source"],
                    "domain_language/"+domain+"/"+lang]:
            groups[key+"/"+kind].append(r)
        if lang != "en":
            groups["language/non-en/"+kind].append(r)
    return dict(metrics={k:summarize(v,params) for k,v in groups.items()},stress=paired(rows,params))
