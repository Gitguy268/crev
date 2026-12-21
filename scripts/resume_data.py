"""Resume the recorded private challenge after queue delays. Never submit or publish."""
import datetime
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from storage import ROOT, preflight, save


def command(*args):
    # Kaggle CLI can defer an OAuth refresh until 30 minutes after expiry.
    # Retry only harmless reads. A lost push response requires reconciliation.
    checks=args[:3]==("kaggle","kernels","status") or args[:2]==("kaggle","quota")
    deadline=time.monotonic()+2100
    while True:
        preflight(15_000_000)
        try:
            p=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,
                timeout=1800 if args[:3]==("kaggle","kernels","output") else 300)
        except subprocess.TimeoutExpired:
            if not checks or time.monotonic()>=deadline:
                raise
        else:
            if not p.returncode:
                return p.stdout
            if not checks or time.monotonic()>=deadline:
                raise RuntimeError(f"{args[0]} {args[1]} exited {p.returncode}")
        time.sleep(90)


def student_key(config):
    if config.get("fields") or config.get("fields_eval") or config.get("temporal"):
        return "student_v3"
    return "student_v2" if config.get("corrected") else "student"


def job_key(config):
    if config.get("text_eval"):
        return "text_"+config["text_eval"]
    if "baseline" in config:
        return config["baseline"]
    if "split" in config:
        return ("joined_" if config.get("joined") else "")+config["split"]
    for key in ("regions","binding","text","route","fields","temporal"):
        if config.get(key):
            return key
    return "overfit" if config["sanity"] else "training"


def v1_notice(name):
    # Preserve the byte-identical notices in existing private data packs.
    assert name in ("NOTICE","LICENSE","licenses.json")
    return subprocess.check_output(["git","show",f"2d31ff015069ddd7fb2bf196f3b84296d4aed8c4:{name}"],cwd=ROOT)


def read(name):
    return json.loads((ROOT / name).read_bytes())


def write(name, value):
    save(name, (json.dumps(value, indent=2) + "\n").encode())


def record(progress, files):
    progress["last_update"] = datetime.datetime.now(datetime.UTC).isoformat()
    progress["commit"] = command("git", "rev-parse", "HEAD").strip()
    for path in files:
        p = ROOT / path
        with p.open("rb") as f:
            progress["artifacts"][str(path)] = dict(bytes=p.stat().st_size,
                sha256=hashlib.file_digest(f, "sha256").hexdigest())
    write("state/progress.json", progress)


def resume():
    preflight(250_000_000)
    progress = read("state/progress.json")
    if progress["phase"] != 1 or progress["gates"][1] == "PASS":
        return
    ledger = read("state/quota_ledger.json")
    kernel = "lucasvandeweerd/veldiq-teacher-challenge"
    run = next(r for r in reversed(ledger["runs"]) if r["kernel"] == kernel)
    version = run["version"]
    if version != 1:
        raise ValueError("Confirm the input and output paths for the new version")
    ref = f"{kernel}/{version}"
    status = re.search(r"KernelWorkerStatus\.([A-Z_]+)", command("kaggle","kernels","status",ref))[1]
    print(ref, status, flush=True)
    now = datetime.datetime.now(datetime.UTC).isoformat()
    run.update(status=status, observed=now)
    progress["kaggle_runs"][ref] = status
    ledger.update(checked=now, last_account_check=json.loads(command("kaggle","quota","--format","json")))
    write("state/quota_ledger.json", ledger)
    record(progress, ["state/quota_ledger.json"])
    if status in {"QUEUED", "RUNNING", "SUBMITTED"}:
        return
    if status != "COMPLETE":
        raise RuntimeError("Investigate the terminal kernel status before retrying")
    folder = Path("datasets/teacher/challenge1")
    files = [folder / "runtime.json", folder / "soft.jsonl"]
    if not all((ROOT / p).is_file() for p in files):
        command("kaggle","kernels","output",ref,"-q","-p",str(folder),
                "--file-pattern",r"^(runtime\.json|soft\.jsonl)$")
    runtime = read(files[0])
    assert runtime["devices"] == ["Tesla T4", "Tesla T4"]
    assert 0 < runtime["seconds"] < run["limit_s"]
    run.update(actual_gpu_h=runtime["seconds"]/3600,
               actual_basis="Script wall time on T4 pair, excluding provisioning and teardown")
    write("state/quota_ledger.json", ledger)
    progress["active_kaggle_runs"] = [x for x in progress["active_kaggle_runs"] if x != ref]
    record(progress, files + ["state/quota_ledger.json"])
    registry = {(r["name"], r["revision"]) for r in read("licenses.json") if r["role"] == "runtime"}
    pending = {name:v for name,v in runtime["versions"].items() if (name,v) not in registry}
    for script in ("audit_teacher", "audit_challenge", "verify_data", "curriculum"):
        preflight(250_000_000)
        subprocess.run([sys.executable, "-B", f"scripts/{script}.py"], cwd=ROOT, check=True)
    report = read("datasets/hashes/curriculum.json")
    quality = read("logs/challenge_quality.json")
    assert len(report["cells"]) == 176 and report["teacher"] == 173 + sum(x["accepted"] for x in quality.values())
    progress["metrics"]["teacher_challenge"] = quality
    progress["data"]["curriculum"] = {k:v for k,v in report.items() if k != "cells"}
    progress["remaining_gate_1"] = ["Review teacher challenge quality and runtime audit before training"]
    progress["runtime_review"] = pending
    record(progress, [folder/"accepted.jsonl","logs/quality.json","logs/challenge_quality.json",
                      "datasets/hashes/manifest.json","datasets/hashes/curriculum.json",
                      "datasets/processed/curriculum.jsonl"])
    print("Runtime revisions to check", pending)


if __name__ == "__main__":
    try:
        resume()
    except (Exception, KeyboardInterrupt) as exc:
        path = ROOT / "logs/incidents.md"
        prior = path.read_bytes() if path.exists() else b""
        stamp = datetime.datetime.now(datetime.UTC).isoformat()
        save(path, prior + f"\n{stamp} Data resumption failed ({type(exc).__name__}). Inspect private kernel status and file integrity.\n".encode())
        raise
