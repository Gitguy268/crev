"""Collect an exact student run, reconcile measured hours and validate the checkpoint."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import sys

from resume_data import job_key, student_key, command, preflight, read, record, ROOT, save, write


def incident(ref, reason):
    path = ROOT / "logs/incidents.md"
    prior = path.read_bytes() if path.exists() else b""
    entry = f"{ref} {reason}"
    if entry.encode() not in prior:
        save(path, prior + f"\n{datetime.datetime.now(datetime.UTC).isoformat()} {entry}\n".encode())


def collect_scores(p, ledger, job, ref, config, name, v):
    import gzip
    from collections import Counter
    from calibrate import fit
    student=p[student_key(config)]
    split = config["split"]
    folder = Path("evals") / f"{name}-v{v}"
    preflight(1_500_000_000)
    (ROOT / folder).mkdir(exist_ok=True)
    report = folder/"runtime.json"
    if not (ROOT / report).is_file():
        command("kaggle","kernels","output",ref,"-q","-p",str(folder),
                "--file-pattern",rf"^(runtime\.json|{split}-[0-9]{{6}}\.jsonl\.gz)$")
    data = read(report)
    assert data["devices"] == ["Tesla T4","Tesla T4"] and data["versions"] == config["versions"]
    assert data["split"] == split and data["manifest"] == config["manifest"]
    assert 0 < data["seconds"] < job["limit_s"]
    if "baseline" not in config:
        assert data["parent"]["sha256"] == p["artifacts"][student["best"]]["sha256"]
        assert data["parameters"] == config.get("parameters",460994498)
        if config.get("specialists"):
            assert data["replica_check"]["max_abs"]<.01
            assert len(data["peak_per_gpu"])==2 and min(data["peak_per_gpu"])>0
            assert len(data["groups_per_gpu"])==2 and min(data["groups_per_gpu"])>0
            assert sum(data["groups_per_gpu"])==data["completed_groups"]-config.get("offset",0)
            branches=["region_branch","binding_branch","text_branch","route_branch"]
            if config.get("fields_eval"):
                branches.append("fields_branch")
            for branch in branches:
                expected=p["artifacts"][student[branch]["best"]]["sha256"]
                assert data["parent"][branch]["sha256"]==expected
            if config.get("nli"):
                assert data["nli_probe"]["fanout_max_probability_drift"]<=.01
    else:
        assert data["parameters"] > 0 and not data["parent"]
    counts = Counter()
    paths, calibration = [report], []
    offset = config.get("offset",0)
    end = data["completed_groups"]
    groups = config.get("panel",config["groups"])
    assert offset < end <= groups
    assert sorted(data["files"]) == [f"{split}-{i:06d}.jsonl.gz" for i in range(offset,end,config.get("shard",250))]
    for filename,digest in sorted(data["files"].items()):
        path = folder / filename
        if not (ROOT / path).exists():
            preflight(100_000_000)
            command("kaggle","kernels","output",ref,"-q","-p",str(folder),
                    "--file-pattern","^"+re.escape(filename)+"$")
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest
        paths.append(path)
        with gzip.open(ROOT / path,"rb") as f:
            for r in map(json.loads,f):
                assert r["split"] == split
                counts[r["variant"]] += 1
                if split == "calibration":
                    calibration.append(r)
    assert counts == data["counts"]
    complete = not offset and end == groups
    if complete:
        assert counts["clean"] == config["clean"]
        if "extra_manifest" in config:
            path=folder/"financial.jsonl"
            if not (ROOT/path).exists():
                preflight(20_000_000)
                command("kaggle","kernels","output",ref,"-q","-p",str(folder),"--file-pattern",r"^financial\.jsonl$")
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==data["financial_sha256"]
            paths.append(path)
            subset="holdout" if split=="test" else "calibration"
            directory=ROOT/f"datasets/fields-{subset}-v3"
            assert hashlib.sha256((directory/"fields.json").read_bytes()).hexdigest()==config["extra_manifest"]
            file=directory/f"financial-{subset}.jsonl"
            assert hashlib.sha256(file.read_bytes()).hexdigest()==read(directory/"fields.json")[file.name]
            extra=list(map(json.loads,(ROOT/path).read_bytes().splitlines()))
            assert len(extra)==(2017 if split=="test" else 2033)
            for i,(r,(_,_,y)) in enumerate(zip(extra,map(json.loads,file.read_bytes().splitlines()),strict=True)):
                assert r["case_id"]==f"finance/{subset}/{i}" and r["split"]==subset
                assert r["labels"]==["contradiction","entailment","neutral"] and r["target"]==r["labels"][y]
                assert r["readout"]=="finance" and len(r["logits"])==3
            if split=="calibration":
                calibration.extend(extra)
        if split == "calibration":
            import math
            check=fit(calibration,config.get("frozen"))
            def verify(a,b):
                if isinstance(a,dict):
                    assert a.keys()==b.keys()
                    for k in a:
                        verify(a[k],b[k])
                else:
                    assert math.isclose(a,b,rel_tol=1e-7)
            verify(check,data["calibrator"]["parameters"])
            write(folder/"temperatures.json", data["calibrator"])
            paths.append(folder/"temperatures.json")
        if split == "test" and "baseline" not in config:
            for k in ("reverse","shuffle1","shuffle2"):
                assert counts[k] == 39060
            for k in ("text_attack","image_attack","nonsense"):
                assert counts[k] == 2880
        if "extra_manifest" in config:
            from metrics import summarize
            params=(data if split=="calibration" else p["metrics"][student["joined_calibration_ref"]])["calibrator"]["parameters"]
            data["financial_metrics"]=dict(split=subset,raw=summarize(extra,{}),calibrated=summarize(extra,params))
    split = config.get("baseline",split)
    if config.get("joined"):
        split="joined_"+split
    student[split] = "COMPLETE" if complete else "PARTIAL"
    student[split+"_ref"] = ref
    p["metrics"][ref] = data
    p["active_kaggle_runs"].remove(ref)
    job.update(actual_gpu_h=data["seconds"]/3600,
               actual_basis="Script wall time on T4 pair, excluding provisioning and teardown")
    write("state/quota_ledger.json",ledger)
    record(p, ["state/quota_ledger.json",*paths])
    print(split, counts)


def collect():
    p = read("state/progress.json")
    if not p["active_kaggle_runs"]:
        print("No active runs")
        return
    ref, = p["active_kaggle_runs"]
    slug, v = ref.rsplit("/", 1)
    name = slug.removeprefix("lucasvandeweerd/veldiq-")
    assert re.fullmatch("[a-z0-9-]+",name) and v.isdigit() and p["phase"] == 2
    ledger = read("state/quota_ledger.json")
    job, = [r for r in ledger["runs"] if r["kernel"] == slug and r["version"] == int(v)]
    recipe = read(f"configs/{name}.json")
    config = recipe["config"]
    student=p[student_key(config)]
    status = re.search(r"KernelWorkerStatus\.([A-Z_]+)", command("kaggle","kernels","status",ref))[1]
    print(ref, status, flush=True)
    job.update(observed=datetime.datetime.now(datetime.UTC).isoformat(), status=status)
    ledger.update(checked=job["observed"], last_account_check=json.loads(command("kaggle","quota","--format","json")))
    before, after = [next(float(r["used"][:-1]) for r in rows if r["resource"]=="GPU")
                     for rows in [ledger["account"], ledger["last_account_check"]]]
    if ledger["account"][0]["refreshAt"] == ledger["last_account_check"][0]["refreshAt"]:
        ledger["observed_account_delta_h"] = round(after-before, 3)
    write("state/quota_ledger.json", ledger)
    key=job_key(config)
    p["kaggle_runs"][ref] = status
    student[key] = status if status != "COMPLETE" else "VERIFYING"
    record(p, ["state/quota_ledger.json"])
    if status in {"QUEUED","RUNNING","SUBMITTED","STARTING"}:
        return
    if status != "COMPLETE":
        incident(ref, f"Kernel {status}. Inspect filtered logs and recover before retry.")
        raise RuntimeError(status)
    if config.get("temporal") and "split" not in config:
        from report_temporal import collect_temporal
        return collect_temporal(p,ledger,job,ref,config,name,v)
    if config.get("text_eval"):
        from report_text import collect_text
        return collect_text(p,ledger,job,ref,config,name,v)
    if "split" in config:
        return collect_scores(p,ledger,job,ref,config,name,v)
    folder = Path("checkpoints/0.5b") / f"{name}-v{v}"
    preflight(200_000_000)
    (ROOT / folder).mkdir(exist_ok=True)
    report, ckpt = folder / "runtime.json", folder / "checkpoint.pt"
    if not all((ROOT / path).is_file() for path in [report,ckpt]):
        command("kaggle","kernels","output",ref,"-q","-p",str(folder),
                "--file-pattern",r"^(runtime\.json|checkpoint\.pt)$")
    data = read(report)
    assert data["devices"] == ["Tesla T4","Tesla T4"] and data["versions"] == config["versions"]
    assert 0 < data["seconds"] < job["limit_s"] and data["parameters"] == config.get("parameters",460994498)
    with (ROOT / ckpt).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == data["checkpoint"]
    assert data["start_step"] < data["step"] <= data["steps"]
    branch = student
    if config.get("binding"):
        assert data["parent"]["sha256"] == p["artifacts"][student["region_branch"]["best"]]["sha256"]
        assert data["manifest"]==config["manifest"] and data["steps"]*config["batch"]==21000*config["epochs"]
        branch=student.setdefault("binding_branch",{})
    elif config.get("fields"):
        assert data["manifest"]==config["manifest"] and data["samples"]==33859 and data["gui"]==1000
        assert data["steps"]*config["batch"]==33859*config["epochs"]
        branch=student.setdefault("fields_branch",{})
        if data["start_step"]:
            assert data["parent"]["ref"]==branch["last_training"]
            assert data["start_step"]==p["metrics"][branch["last_training"]]["step"]
    elif config.get("route"):
        assert data["manifest"]==config["manifest"] and data["samples"]==2183
        assert data["steps"]*config["batch"]==2183*config["epochs"]
        branch=student.setdefault("route_branch",{})
    elif config.get("text"):
        import math
        assert data["manifest"]==config["manifest"]
        assert data["steps"]==math.ceil(267669/config["batch"])*config["epochs"]
        branch=student.setdefault("text_branch",{})
        if data["start_step"]:
            assert data["parent"]["ref"]==branch["last_training"]
            assert data["start_step"]==p["metrics"][branch["last_training"]]["step"]
    elif config.get("regions"):
        assert data["manifest"] == config["manifest"]
        assert data["steps"]*config["batch"] == 5200*config["epochs"]
        branch = student.setdefault("region_branch",{})
    else:
        assert data["samples"] == (2 if config["sanity"] else 8160)
        assert data["steps"] * config["batch"] == data["samples"] * config["epochs"]
    files = ["state/quota_ledger.json",report,ckpt]
    if data.get("validation"):
        best = folder / "best.pt"
        if not (ROOT / best).is_file():
            preflight(30_000_000)
            command("kaggle","kernels","output",ref,"-q","-p",str(folder),"--file-pattern",r"^best\.pt$")
        assert hashlib.sha256((ROOT / best).read_bytes()).hexdigest() == data["best_sha256"]
        winner = max(data["validation"],key=lambda r:r["mean"])
        assert winner["mean"] == data["best_mean"] and winner["step"] == data["best_step"]
        files.append(best)
        if winner["mean"] > branch.get("best_mean",float("-inf")):
            branch.update(best=str(best),best_mean=winner["mean"],best_step=winner["step"])
            if config.get("fields"):
                branch["best_ref"]=ref
    job.update(actual_gpu_h=data["seconds"]/3600,
               actual_basis="Script wall time on T4 pair, excluding provisioning and teardown")
    write("state/quota_ledger.json",ledger)
    p["metrics"][ref] = data
    p["active_kaggle_runs"].remove(ref)
    if config.get("regions") or config.get("binding") or config.get("text") or config.get("route") or config.get("fields"):
        student[key] = "COMPLETE" if data["step"] == data["steps"] else "PAUSED"
        branch.update(checkpoint=str(ckpt),last_training=ref)
    elif config["sanity"]:
        passed = data.get("overfit") and data["step"] == data["steps"] and data["restore"] == 50
        passed = passed and data["replay_max_abs"] <= 1e-6 and data["losses"][-1][1] < .03
        student[key] = "PASS" if passed else "FAILED"
        if not passed:
            incident(ref, "Overfit or checkpoint replay missed the threshold. Full training blocked.")
    else:
        student[key] = "COMPLETE" if data["step"] == data["steps"] else "PAUSED"
        if "resume" in recipe:
            previous = student["last_training"]
            parent = p["metrics"][previous]
            assert data["parent"] == dict(sha256=parent["checkpoint"],step=parent["step"],ref=previous)
            assert data["start_step"] == parent["step"]
            student["resume"] = "PASS"
        student.update(checkpoint=str(ckpt),last_training=ref)
    record(p, files)
    print(student, data["losses"][-3:])


if __name__ == "__main__":
    try:
        collect()
    except Exception as exc:
        incident(str(read("state/progress.json")["active_kaggle_runs"]), f"Collection stopped ({type(exc).__name__})")
        raise
