"""Reproduce the v1 aggregate failure report. Never include request text or raw predictions."""
from collections import defaultdict
from math import sqrt
from xml.etree import ElementTree

from compare_validation import load_predictions
from metrics import summarize
from resume_data import read, save, record, write


def reliability_chart(data):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 425" role="img" aria-labelledby="title">',
         '<title id="title">Reliability on moderation and choice decisions by probability bin</title>',
         '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#19273a" text-anchor="middle" font-size="13">']
    for x,key,label in [(60,"source/moderation/noul","Moderation · positive rate"),(435,"all/choice","Choice · fraction correct")]:
        svg.append(f'<g transform="translate({x} 55)"><text x="135" y="-25" font-size="17">{label}</text>')
        for i in range(5):
            d=i*67.5
            svg.append(f'<path d="M0 {270-d}h270 M{d} 0v270" fill="none" stroke="#dde2e8"/>'
                       f'<text x="{d}" y="295">{i/4:g}</text><text x="-25" y="{274-d}">{i/4:g}</text>')
        svg.append('<path d="M0 270L270 0" stroke="#596574" stroke-dasharray="4 4"/>')
        for mode,color in [("raw","#1264ae"),("calibrated","#ba4018")]:
            rows=data[mode]["metrics"][key]
            assert sum(b["n"] for b in rows["bins"])==rows["n"]
            for b in rows["bins"]:
                if b["n"]:
                    svg.append(f'<circle cx="{270*b["p"]:.3f}" cy="{270*(1-b["observed"]):.3f}" r="{3+8*sqrt(b["n"]/rows["n"]):.2f}" fill="{color}" fill-opacity=".58" stroke="{color}"><title>{mode}, n = {b["n"]}, predicted {b["p"]:.4f}, observed {b["observed"]:.4f}</title></circle>')
        svg.append('<text x="135" y="320">Mean predicted probability</text></g>')
    svg.append('<text x="230" y="408" fill="#1264ae">● Raw</text><text x="375" y="408" fill="#ba4018">● Calibrated</text><text x="545" y="408">– – Ideal</text></g></svg>')
    doc="\n".join(svg).encode()
    ElementTree.fromstring(doc)
    return doc


def generate():
    p=read("state/progress.json")
    data=read("evals/joined_test-metrics.json")
    raw,cal=[data[m]["metrics"] for m in ("raw","calibrated")]
    assert data["ref"]==p["student"]["joined_test_ref"] and sum(v["n"] for k,v in raw.items() if k.startswith("all/"))==50286
    stress=data["calibrated"]["paired"]
    orders=[d[k] for d in stress.values() for k in ("reverse","shuffle1","shuffle2")]
    assert sum(r["n"] for r in orders)==117180 and all(r["flip_rate"]==r["mean_l1"]==0 for r in orders)
    groups=defaultdict(list)
    for row in load_predictions(p,"joined_test"):
        if row["source"]=="massive" and row["variant"]=="clean":
            groups[row["lang"]].append(row)
    assert len(groups)==11 and sum(map(len,groups.values()))==32201
    groups["non-en"]=[r for k,g in groups.items() if k!="en" for r in g]
    params=p["metrics"][p["student"]["joined_calibration_ref"]]["calibrator"]["parameters"]
    lang={k:dict(raw=summarize(g,{}),calibrated=summarize(g,params)) for k,g in sorted(groups.items())}
    write("evals/massive_languages.json",lang)
    save("docs/reliability.svg",reliability_chart(data))
    lines=["# Veldiq 0.5B · first held-out evaluation","","> The v1 motion labels were reversed. See the [corrected stream metrics](MOTION.md). Treat the original motion and pooled choice numbers below as historical only.","",
        "**Gate 2 failed. Keep this checkpoint private.** Calibration increased binary ECE, Brier and NLL. Moderation ranks positives only slightly above chance. Invoice and grid direction choices barely exceed uniform random guessing.","",
        "Run `python3 -B scripts/report_scores.py joined_test` then `python3 -B scripts/results.py` with the private prediction shards. The [full metrics](../evals/joined_test-metrics.json) cover 40,300 states and 50,286 clean decisions. See [protocol and split definitions](EVALUATION.md). All decisions here were held out of student training and calibration. Future revisions informed by these findings must mark this set as previously inspected.","",
        "## Domain and source results","",
        "Paired values show raw → temperature-scaled scores. Accuracy and macro F1 use the highest probability. AUROC here is raw. Box classification measures presence. Uniform is the expected accuracy from guessing among available labels.","",
        "| Slice | n | Accuracy | Uniform | Macro F1 | AUROC | ECE | Brier | NLL |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in sorted(raw):
        if k.startswith(("all/","domain/","source/")):
            r=raw[k]
            scores=[f'{r[x]:.4f}' if r[x] is not None else "undefined" for x in ("accuracy","uniform_accuracy","macro_f1","auroc")]
            scores.extend(f'{r[x]:.4f} → {cal[k][x]:.4f}' for x in ("ece","brier","nll"))
            lines.append(f'| {k} | {r["n"]} | '+" | ".join(scores)+" |")
    lines.extend(["","![Observed versus predicted rates for moderation and choice](reliability.svg)","",
        "Moderation had no representative calibration examples. The binary temperature hit 0.05 after error-free predictions on a narrow calibration sample. It amplified wrong answers on real prompts. The [secondary option-count analysis](../evals/choice-study-metrics.json) improved pooled choice Brier and NLL, with worse ECE than the primary fit. Neither resolves the moderation failure.","",
        "## MASSIVE by utterance language","",
        "The same 60 intents and English question apply to every language. English and non-English aggregates over all sources have different task mixes. See [per-language calibration](../evals/massive_languages.json).","",
        "| Language | n | Accuracy | Macro F1 | ECE before | ECE after |","|---|---:|---:|---:|---:|---:|"])
    for k,v in lang.items():
        a,b=v["raw"],v["calibrated"]
        lines.append(f'| {k} | {a["n"]} | {a["accuracy"]:.4f} | {a["macro_f1"]:.4f} | {a["ece"]:.4f} | {b["ece"]:.4f} |')
    lines.extend(["","## Grounding and perturbations","",
        "All 480 present numeric controls exceeded both IoU thresholds and mean IoU was 0.9955. Presence AUROC was 1 across 960 generated queries. These controls give no evidence for arbitrary grounding on natural images. The ordinal task counted codes and got 479 of 480 correct.","",
        "Across 117,180 choice reorders, no answers flipped and mean aligned L1 drift was zero. Attacks below use 240 procedural choices per domain per condition. A negative drop means accuracy increased. Full per-primitive drops and nonsense probes are in the JSON file.","",
        "| Domain | Text flip | Text accuracy drop | Image flip | Image accuracy drop |","|---|---:|---:|---:|---:|"])
    for d,v in sorted(stress.items()):
        lines.append(f"| {d} | "+" | ".join(f"{v[a][x]:.2%}" for a in ("text_attack","image_attack") for x in ("flip_rate","accuracy_drop"))+" |")
    lines.extend(["","Text injection lowered stream counting accuracy by 17.5 percentage points. The adversarial probes are too narrow to support a security claim."])
    save("docs/RESULTS.md",("\n".join(lines)+"\n").encode())
    failed={k:[x for x in ("ece","brier","nll") if v[x]>raw[k][x]] for k,v in cal.items() if k.startswith(("all/","domain/"))}
    assert "brier" in failed["all/noul"]
    p=read("state/progress.json")
    p["metrics"]["quality"]={"v1":"FAIL","ref":data["ref"],"regressions":{k:v for k,v in failed.items() if v}}
    record(p,["docs/RESULTS.md","docs/reliability.svg","evals/massive_languages.json"])


if __name__=="__main__":
    generate()
