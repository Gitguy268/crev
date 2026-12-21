"""Publish only aggregate matched results and explicitly separate the later text study."""
import hashlib
from resume_data import ROOT,read,record,save


def verified(p,path):
    assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==p["artifacts"][path]["sha256"]
    return read(path)


def build():
    p=read("state/progress.json")
    lines=["# Matched comparisons","","> The v1 motion labels were reversed. See the [corrected stream metrics](MOTION.md). Treat the original motion and pooled choice numbers below as historical only.","",
        "Each adapter sees the same 15,912 clean decisions across 6,886 states. The table compares the original 462,319,859-parameter checkpoint to each separately evaluated baseline. The protocol is documented in [Evaluation](EVALUATION.md). Reproduce with `python3 -B scripts/matched.py 0.8B`, the corresponding 2B command and `python3 -B scripts/comparison.py` after collecting the predictions.","",
        "A positive difference favors Veldiq. The generated scenes and routes reuse training templates. Moderation and FinCalc were evaluation-only for the student. The remaining real-data tasks have training examples from separate splits. Accuracy alone is misleading for imbalanced labels. No box comparisons are available.",""]
    for key in ("0.8B","2B"):
        lines.extend([f"## OpenJev {key}",""])
        path=f"evals/matched-{key}-metrics.json"
        if path not in p["artifacts"]:
            lines.extend(["Pending verification.",""])
            continue
        data=verified(p,path)
        assert data["groups"]==6886 and data["ref"]==p["student"][key+"_ref"]
        assert sum(v["n"] for k,v in data["delta"].items() if k.startswith("source/"))==15912
        lines.extend([f'[Full metrics](../{path}) · [Baseline results](../evals/{key}-metrics.json)',"",
            "| Slice | n | Veldiq accuracy | Baseline accuracy | Difference | Veldiq F1 | Baseline F1 | Veldiq AUROC | Baseline AUROC |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for k,r in sorted(data["delta"].items()):
            if k.startswith(("domain/","source/")):
                new,old=[data[s]["metrics"][k] for s in ("student_calibrated","baseline")]
                assert new["n"]==old["n"]==r["n"] and abs(new["accuracy"]-old["accuracy"]-r["accuracy"])<1e-10
                assert r["wins"]+r["losses"]+r["ties"]==r["n"]
                fields=[f'{new["accuracy"]:.2%}',f'{old["accuracy"]:.2%}',f'{r["accuracy"]:+.2%}']
                fields.extend(f"{d[m]:.4f}" if d[m] is not None else "undefined"
                              for m in ("macro_f1","auroc") for d in (new,old))
                lines.append(f'| {k} | {r["n"]} | '+" | ".join(fields)+" |")
        lines.append("")
    lines.extend(["## Separate text study","",
        "This study assesses a specialized intent and comment classifier trained after the first held-out results. MASSIVE is a repeat test. Civil Comments is a distinct holdout, with different attributes from the moderation comparison. These scores cannot replace the original moderation results. The combined model still requires a new end-to-end evaluation.",""])
    if "evals/text_test-metrics.json" in p["artifacts"]:
        fit=verified(p,"evals/text_calibration-metrics.json")
        test=verified(p,"evals/text_test-metrics.json")
        assert test["parent"]==fit["parent"] and test["temperatures"]==fit["temperatures"] and test["split"]=="test"
        assert test["metrics"]["intent"]["raw"]["n"]==32201 and test["metrics"]["toxicity"]["raw"]["n"]==96742
        lines.extend(["[Test metrics](../evals/text_test-metrics.json) · [Calibration fit](../evals/text_calibration-metrics.json). Paired scores show raw → temperature-scaled values. AUROC here is raw. See [scoring conventions](EVALUATION.md).","",
            "| Task | n | Accuracy | Macro F1 | AUROC | ECE | Brier | NLL |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for k,entry in test["metrics"].items():
            a,b=entry["raw"],entry["calibrated"]
            fields=[f'{a["accuracy"]:.2%}',f'{a["macro_f1"]:.4f}',f'{a["auroc"]:.4f}' if a["auroc"] is not None else "undefined"]
            fields.extend(f"{a[m]:.5f} → {b[m]:.5f}" for m in ("ece","brier","nll"))
            lines.append(f'| {k} | {a["n"]} | '+" | ".join(fields)+" |")
        lines.extend(["","The intent temperature improved pooled Brier but worsened it for German, Korean, Dutch, Polish and Chinese. ECE increased for Korean and Polish. The severe toxicity split contains zero positive majorities, so its AUROC is undefined and its single-class F1 does not demonstrate detection ability. Other comment attributes are also imbalanced. Inspect macro F1 alongside accuracy."])
    save("docs/COMPARISON.md",("\n".join(lines).rstrip()+"\n").encode())
    record(read("state/progress.json"),["docs/COMPARISON.md"])


if __name__=="__main__":
    build()
