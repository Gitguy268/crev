"""Fit temperatures on held-out calibration predictions and apply to aligned logits."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path


def distribution(logits, temperature=1.0):
    if not logits or not all(map(math.isfinite, logits)) or not 0 < temperature < math.inf:
        raise ValueError("Invalid logits or temperature")
    peak = max(logits)
    numerators = [math.exp((z-peak)/temperature) for z in logits]
    total = sum(numerators)
    return [v/total for v in numerators]


def index(row):
    if row["primitive"] == "box":
        return int(row["target"] is not None)
    if row["primitive"] == "noul":
        assert type(row["target"]) is bool
        return int(row["target"])
    return row["labels"].index(row["target"])


def winner(row, probs):
    labels = row.get("labels", [False,True])
    assert len(labels) == len(probs) == len(set(labels))
    return min(range(len(probs)), key=lambda j: (-probs[j], str(labels[j])))


def temperature(cases):
    # NLL is convex in inverse temperature. Bisection finds the bounded optimum.
    if not cases:
        raise ValueError("No calibration records")
    lo, hi = .05, 20.
    if all(max(z) == min(z) for z,_ in cases):
        return 1.
    for _ in range(40):
        beta = (lo+hi)/2
        derivative = 0.
        for logits, target in cases:
            probs = distribution(logits, 1/beta)
            derivative += sum(p*(z-logits[target]) for p,z in zip(probs, logits))
        if derivative > 0:
            hi = beta
        else:
            lo = beta
    return 2/(lo+hi)


def confidence_logits(probability):
    p = max(1e-12,min(1-1e-12, probability))
    return [0., math.log(p)-math.log1p(-p)]


def fit(rows):
    by_kind, seen = defaultdict(list), set()
    for r in rows:
        key = r["case_id"],r["question_id"]
        if r["split"] != "calibration" or r["variant"] != "clean" or key in seen:
            raise ValueError("Expected unique clean calibration predictions only")
        seen.add(key)
        by_kind[r["primitive"]].append(r)
    if set(by_kind) != {"noul","choice","score","box"}:
        raise ValueError("Incomplete calibration coverage")
    result = {}
    for kind, group in by_kind.items():
        t = temperature([(r["logits"],index(r)) for r in group])
        entry = dict(temperature=t,n=len(group))
        if kind in {"choice","score"}:
            cases = []
            for r in group:
                if len(r["logits"]) == 1:
                    continue
                probs = distribution(r["logits"],t)
                cases.append((confidence_logits(max(probs)),int(winner(r,probs)==index(r))))
            entry["confidence_temperature"] = temperature(cases)
        result[kind] = entry
    return result


def settings(r,params):
    kind=r["primitive"]
    if kind=="choice" and "by_choice_count" in params:
        return params["by_choice_count"].get(str(len(r["logits"])),{})
    return params.get(kind,{})


def decide(r, params):
    kind = r["primitive"]
    entry = settings(r,params)
    probs = distribution(r["logits"],entry.get("temperature",1.))
    if kind == "noul":
        return {"p":probs[1]}
    if kind == "box":
        return dict(**r["box"],presence=probs[1])
    labels = r["labels"]
    i = winner(r, probs)
    confidence = 1. if len(labels)==1 else distribution(
        confidence_logits(max(probs)),entry.get("confidence_temperature",1.))[1]
    result = dict(probabilities=probs,confidence=confidence)
    if kind == "choice":
        result.update(label=labels[i],labels=labels)
    else:
        result.update(value=sum(p*level for p,level in zip(probs,labels)),legend=labels)
    return result


def calibrate(path):
    data = Path(path).read_bytes()
    result = fit(map(json.loads,data.splitlines()))
    return dict(sha256=hashlib.sha256(data).hexdigest(),parameters=result)
