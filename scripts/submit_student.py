"""Build a self-contained private script and submit one tracked T4 run."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from resume_data import command, preflight, read, record, ROOT, save, write


def bundle(config):
    prefix = (ROOT / "scripts/kaggle/teacher/teacher.py").read_text().split("import base64")[0]
    assert "nvidia-smi" in prefix and "torch.cuda.is_available()" in prefix and "sys.exit(2)" in prefix
    parts = [prefix]
    for name in ("model", "objective", "fit"):
        lines = (ROOT / f"src/train/{name}.py").read_text().splitlines()
        parts.append("\n".join(line for line in lines if not line.startswith("from train.")))
    parts.append(f"run({config!r}, start, versions, devices)\n")
    code = "\n\n".join(parts)
    compile(code, "student.py", "exec")
    return code.encode()


def submit(name, launch):
    assert re.fullmatch("[a-z0-9-]+", name)
    p = read("state/progress.json")
    assert p["gates"][:2] == ["PASS", "PASS"] and p["phase"] == 2
    recipe = read(f"configs/{name}.json")
    config = recipe["config"]
    if not config["sanity"]:
        assert p["student"]["overfit"] == "PASS"
    folder = ROOT / "state" / name
    preflight()
    folder.mkdir(exist_ok=True)
    metadata = read("scripts/kaggle/teacher/kernel-metadata.json")
    slug = "lucasvandeweerd/veldiq-" + name
    dataset = "lucasvandeweerd/veldiq-student-v1"
    metadata.update(id=slug, title="Veldiq " + name.replace("-", " ").title(), code_file="student.py",
                    dataset_sources=[dataset], kernel_sources=recipe.get("kernel_sources", []))
    assert metadata["is_private"] and metadata["enable_gpu"] and not metadata["enable_tpu"]
    assert metadata["machine_shape"] == "NvidiaTeslaT4"
    source = bundle(config)
    assert 0 < config["stop_s"] <= 39000 and config["stop_s"]+120 <= recipe["limit_s"] <= 39500
    save(folder / "student.py", source)
    write(folder / "kernel-metadata.json", metadata)
    assert {x.name for x in folder.iterdir()} == {"student.py", "kernel-metadata.json"}
    digest = hashlib.sha256(source).hexdigest()
    print(name, digest, flush=True)
    if not launch:
        return
    ledger = read("state/quota_ledger.json")
    assert not p["active_kaggle_runs"] and all(r["status"] in ("COMPLETE","ERROR","CANCELLED","FAILED") for r in ledger["runs"])
    assert not any(r.get("script_sha256") == digest and r["status"] == "COMPLETE" for r in ledger["runs"])
    assert command("kaggle","datasets","status",dataset).strip() == "ready"
    assert command("git","status","--porcelain").strip() == ""
    quota = json.loads(command("kaggle","quota","--format","json"))
    print(quota, flush=True)
    assert float(next(i["remaining"][:-1] for i in quota if i["resource"]=="GPU"))*3600 > recipe["limit_s"]
    entry = dict(kernel=slug, before=quota, estimated_gpu_h=recipe["estimated_gpu_h"], limit_s=recipe["limit_s"],
                 script_sha256=digest, commit=command("git","rev-parse","HEAD").strip(), actual_gpu_h=None,
                 submitted=datetime.datetime.now(datetime.UTC).isoformat(), status="SUBMITTING")
    ledger["runs"].append(entry)
    write("state/quota_ledger.json", ledger)
    preflight()
    r = subprocess.run(["kaggle","kernels","push","-p",str(folder),"--timeout",str(recipe["limit_s"]),
                       "--accelerator","NvidiaTeslaT4"], capture_output=True, text=True)
    match = re.search(r"version (\d+)",r.stdout+r.stderr,re.I)
    if r.returncode or not match:
        entry.update(status="CHECK_SUBMISSION")
        write("state/quota_ledger.json",ledger)
        raise RuntimeError("Verify the private kernel and submission status before retrying")
    entry.update(status="SUBMITTED", version=int(match[1]))
    ref = slug + "/" + match[1]
    p["active_kaggle_runs"].append(ref)
    p["kaggle_runs"][ref] = "SUBMITTED"
    p["student"]["dataset"] = dataset
    p["student"]["overfit" if config["sanity"] else "training"] = "SUBMITTED"
    write("state/quota_ledger.json",ledger)
    record(p, ["state/quota_ledger.json",f"configs/{name}.json",f"state/{name}/student.py"])
    print(ref, flush=True)


if __name__ == "__main__":
    assert sys.argv[2:] in ([], ["--launch"])
    submit(sys.argv[1], sys.argv[2:] == ["--launch"])
