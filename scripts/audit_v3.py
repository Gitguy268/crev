"""Audit the v3 test against the frozen comparison panel and report every blocker."""
from math import comb
from xml.etree import ElementTree

from results import reliability_chart
from resume_data import ROOT,read,save,record,write
import hashlib


def checked(p,path):
    with (ROOT/path).open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==p["artifacts"][path]["sha256"]
    return read(path)


def paired_accuracy(items):
    n=sum(x["n"] for x in items)
    w=sum(x["wins"] for x in items)
    l=sum(x["losses"] for x in items)
    assert n>0 and w+l<=n
    # Exact one-sided paired sign test over discordant decisions. Questions may be correlated.
    prob=sum(comb(w+l,k) for k in range(l+1))/2**(w+l)
    return dict(n=n,wins=w,losses=l,delta=(w-l)/n,p=prob)


def audit():
    p=read("state/progress.json")
    s=p["student_v3"]
    assert s["joined_test"]=="COMPLETE" and s["resume"]==s["overfit"]=="PASS"
    d=checked(p,"evals/v3-test-metrics.json")
    assert d["ref"]==s["joined_test_ref"] and d["parameters"]==647801617
    assert d["cases"]==40300 and d["variants"]["clean"]==50286
    assert d["supplemental_finance"]["split"]=="holdout" and d["supplemental_finance"]["raw"]["n"]==2017
    baseline={k:checked(p,f"evals/v3-matched-{k}-metrics.json") for k in ("0.8B","2B")}
    domains=("general","gui","documents","streams")
    blockers=list(d["regressions"])
    analysis={}
    for name,b in baseline.items():
        assert b["student"]==d["ref"] and b["groups"]==6886 and b["ref"]==p["student"][name+"_ref"]
        analysis[name]={}
        for domain in domains:
            rows={k:v for k,v in b["delta"].items() if k.startswith(f"domain/{domain}/")}
            assert len(rows)==3
            cell=paired_accuracy(list(rows.values()))
            analysis[name][domain]=cell
            if cell["delta"]<=0 or cell["p"]>=.05:
                blockers.append(f"{domain} vs {name}")
            for key,v in rows.items():
                if v["accuracy"]<0:
                    blockers.append(key+" vs "+name)
        assert sum(x["n"] for x in analysis[name].values())==15912
    raw=d["raw"]["metrics"]
    post=d["calibrated"]["metrics"]
    for k,m in raw.items():
        if k.startswith("domain/") and m["accuracy"]<=m["uniform_accuracy"]:
            blockers.append(k+" vs chance")
    if any(post["all/"+k][m]>=raw["all/"+k][m] for k in ("choice","noul") for m in ("ece","brier")):
        blockers.append("no strict pooled improvement for both choice and noul")
    outcome="FAIL" if blockers else "REVIEW"
    lines=["# V3 results · 0.5B", "",f"**Gate 2 · {outcome}**", "",
           "The 647,801,617-parameter model answered 50,286 clean questions in 40,300 states. "
           "The original panel is a repeat comparison. V3 uses supervised financial examples and a four-action visual classifier. "
           "See [design and limits](FIELDS.md). Raw inputs, checkpoints and per-question predictions stay private.","",
           "## Matched choice accuracy","","| Domain | Count | V3 | OpenJev 0.8B | OpenJev 2B |","|---|---:|---:|---:|---:|"]
    for domain in domains:
        key=f"domain/{domain}/choice"
        m=baseline["2B"]["student_calibrated"]["metrics"][key]
        assert m==baseline["0.8B"]["student_calibrated"]["metrics"][key]
        lines.append(f'| {domain} | {m["n"]} | {m["accuracy"]:.2%} | '+
                     " | ".join(f'{b["baseline"]["metrics"][key]["accuracy"]:.2%}' for b in baseline.values())+" |")
    lines+=["","## Full test","","| Slice | Count | Accuracy | Raw macro-F1 | Raw AUROC | ECE pre → post | Brier pre → post | NLL pre → post |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,m in raw.items():
        if not k.startswith(("all/","domain/")) and k not in ("language/en/choice","language/non-en/choice","source/moderation/noul","source/fincalc/choice"):
            continue
        lines.append(f'| {k} | {m["n"]} | {m["accuracy"]:.2%} | {m["macro_f1"]:.4f} | {m["auroc"]:.4f} | '+
                     " | ".join(f'{m[t]:.6f} → {post[k][t]:.6f}' for t in ("ece","brier","nll"))+" |")
    m=raw["all/box"]
    f=d["supplemental_finance"]
    lines+=["",f'Box accuracy measures presence. On {m["present"]} present numeric controls, mean IoU was {m["miou"]:.5f}, '
            f'Acc@0.5 was {m["acc50"]:.2%} and Acc@0.75 was {m["acc75"]:.2%}. '
            "These rendered controls do not establish grounding on natural images. The English test includes finance and other tasks absent in the other languages. "
            "Many unique numeric classes can inflate pooled macro-F1.",
            "",f'The separate 2,017-example financial holdout scored {f["raw"]["accuracy"]:.2%} accuracy. '
            f'ECE moved from {f["raw"]["ece"]:.6f} to {f["calibrated"]["ece"]:.6f} and '
            f'Brier moved from {f["raw"]["brier"]:.6f} to {f["calibrated"]["brier"]:.6f}. '
            "This holdout shares the training generator. It is separate from the repeated 4,000-question financial test.",
            "","![Reliability for binary moderation and choice](reliability-v3.svg)","",
            "## Choice stress tests","","| Domain | Worst order flip | Worst mean L1 | Text attack drop | Image attack drop | Image flips | Nonsense drop |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for domain,m in d["calibrated"]["paired"].items():
        orders=[m[k] for k in ("reverse","shuffle1","shuffle2")]
        lines.append(f'| {domain} | {max(r["flip_rate"] for r in orders):.3%} | {max(r["mean_l1"] for r in orders):.6g} | '
                     f'{m["text_attack"]["accuracy_drop"]:.2%} | {m["image_attack"]["accuracy_drop"]:.2%} | '
                     f'{m["image_attack"]["flip_rate"]:.2%} | {m["nonsense"]["accuracy_drop"]:.2%} |')
    lines+=["","Negative drops indicate increased accuracy. Moderation proxies use a different annotation rubric. Do not rely on these predictions for live safety decisions.",
            "","## Regression checks","",*["* "+x for x in blockers],
            "","The paired sign tests pool supported decisions by domain and exclude ties. Questions within a state may be correlated. "
            "Their one-sided p-values are descriptive. No single result automatically approves promotion.",
            "","[Full metrics](../evals/v3-test-metrics.json) · [Paired checks](../evals/v3-audit.json) · "
            "[0.8B comparison](../evals/v3-matched-0.8B-metrics.json) · [2B comparison](../evals/v3-matched-2B-metrics.json)",""]
    paths=["evals/v3-audit.json","docs/V3_RESULTS.md","docs/reliability-v3.svg"]
    write(paths[0],dict(ref=d["ref"],status=outcome,blockers=blockers,paired=analysis))
    save(paths[1],"\n".join(lines).encode())
    save(paths[2],reliability_chart(d))
    ElementTree.parse(ROOT/paths[2])
    p["metrics"]["quality"].update(v3=outcome,v3_blockers=blockers)
    record(p,paths)
    print(outcome,blockers)


if __name__=="__main__":
    audit()
