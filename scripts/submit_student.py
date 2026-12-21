"""Build a self-contained private script and submit one tracked T4 run."""
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from resume_data import job_key, student_key, command, preflight, read, record, ROOT, save, write


def bundle(config, stop_s, parent=None, pause=None):
    prefix = (ROOT / "scripts/kaggle/teacher/teacher.py").read_text().split("import base64")[0]
    assert "nvidia-smi" in prefix and "torch.cuda.is_available()" in prefix and "sys.exit(2)" in prefix
    parts = [prefix]
    files = [f"src/train/{name}.py" for name in ("model","objective","validation","fit")]
    if config.get("regions") or config.get("binding") or config.get("joined"):
        files += ["src/train/regions.py","src/train/region_fit.py"]
    if config.get("binding"):
        files += ["src/train/binding.py","src/train/binding_fit.py"]
    if config.get("joined"):
        files.append("src/train/binding.py")
    if "split" in config:
        files += ["src/train/predict.py","scripts/calibrate.py","src/train/score.py"]
        if "baseline" in config:
            files.append("src/train/baseline.py")
    if config.get("specialists"):
        files.extend(["src/train/text_fit.py","src/train/route.py","src/train/readouts.py"])
    if config.get("text") or config.get("text_eval"):
        files.append("src/train/text_fit.py")
    if config.get("text_eval"):
        files.append("src/train/text_score.py")
    if config.get("route"):
        files.extend(["src/train/route.py","src/train/route_fit.py"])
    if config.get("fields") or config.get("fields_eval"):
        files.extend(["src/train/fields.py","src/train/fields_fit.py"])
    if config.get("temporal") and "split" not in config:
        files+=["src/train/predict.py","scripts/calibrate.py","src/train/temporal.py"]
    for path in files:
        lines = (ROOT / path).read_text().splitlines()
        parts.append("\n".join(line for line in lines if not line.startswith(("from train.","from calibrate import"))))
    if config.get("temporal") and "split" not in config:
        parts.append(f"temporal_run({config!r}, start, versions, devices, {stop_s}, {parent!r})\n")
    elif config.get("fields"):
        parts.append(f"fields_run({config!r}, start, versions, devices, {stop_s}, {parent!r})\n")
    elif config.get("route"):
        parts.append(f"route_run({config!r}, start, versions, devices, {stop_s})\n")
    elif config.get("text_eval"):
        parts.append(f"score_text({config!r}, start, versions, devices, {stop_s}, {parent!r})\n")
    elif config.get("text"):
        parts.append(f"text_run({config!r}, start, versions, devices, {stop_s}, {parent!r})\n")
    elif config.get("binding"):
        parts.append(f"binding_run({config!r}, start, versions, devices, {stop_s}, {parent!r})\n")
    elif config.get("regions"):
        parts.append(f"region_run({config!r}, start, versions, devices, {stop_s}, {parent!r})\n")
    elif "split" in config:
        parts.append(f"score({config!r}, start, versions, devices, {stop_s}, {parent!r})\n")
    else:
        parts.append(f"run({config!r}, start, versions, devices, {stop_s}, {parent!r}, {pause!r})\n")
    code = "\n\n".join(parts)
    compile(code, "student.py", "exec")
    return code.encode()


def submit(name, launch):
    assert re.fullmatch("[a-z0-9-]+", name)
    p = read("state/progress.json")
    assert p["gates"][:2] == ["PASS", "PASS"] and p["phase"] == 2
    recipe = read(f"configs/{name}.json")
    config = recipe["config"]
    corrected=config.get("corrected",False)
    student=p[student_key(config)]
    if launch and p["metrics"].get("motion_audit",{}).get("student_v1")=="QUARANTINED":
        assert corrected or config.get("baseline") or config.get("text_eval") or config.get("text"), "Rejected v1 decision labels"
    if corrected:
        assert name.startswith(student_key(config).split("_")[1]+"-") and p["metrics"]["motion_audit"]["status"]=="CORRECTED"
        packs=[config["split"]] if "split" in config else ["student"]+(["validation"] if "validation" in config else [])
        if config.get("fields"):
            packs=[]
            assert config["manifest"]==p["artifacts"]["datasets/fields-fit-v3/fields.json"]["sha256"]
        if config.get("temporal") and "split" not in config:
            packs=[]
            assert set(config["manifests"])=={"validation","calibration","test"}
            for split,sha in config["manifests"].items():
                assert sha==p["artifacts"][f"datasets/{split}-v2/{split}.json"]["sha256"]
        for pack in packs:
            file="inputs" if pack=="student" else pack
            key="validation" if pack=="validation" and "split" not in config else "manifest"
            assert config[key]==p["artifacts"][f"datasets/{pack}-v2/{file}.json"]["sha256"]
    parent = None
    branches=["region_branch","binding_branch"]
    if config.get("specialists"):
        assert config["corrected"] and config["joined"]
        branches+=["text_branch","route_branch"]
        if config.get("fields_eval"):
            branches.append("fields_branch")
            if launch:
                assert student["fields"]=="COMPLETE" and job_key(config) not in student
                branch=student["fields_branch"]
                winner=next(r for r in p["metrics"][branch["best_ref"]]["validation"] if r["step"]==branch["best_step"])
                assert min(winner["accuracy"].values())>.60
        registry={(row["name"],row["revision"]) for row in read("licenses.json") if row["role"]=="base"}
        assert all(tuple(x) in registry for x in config["bases"])
        if launch:
            assert student["text"]==student["route"]=="COMPLETE"
            assert student["text_calibration"]=="COMPLETE"
            if config["split"]!="validation":
                review=p["metrics"]["quality"][student_key(config).split("_")[1]+"_validation"]
                assert not review["regressions"] and review["ref"]==student["joined_validation_ref"]
            assert config["frozen"]==read("evals/text_calibration-metrics.json")["temperatures"]
    if config.get("text_eval"):
        split=config["text_eval"]
        assert split in ("calibration","test")
        assert config["encoder"]==read("configs/text-05b.json")["config"]["encoder"]
        assert config["manifest"]==p["artifacts"][f"datasets/text-{split}-v1/text.json"]["sha256"]
        if launch:
            assert student["text"]=="COMPLETE" and "text_"+split not in student
            branch=student["text_branch"]
            sha=p["artifacts"][branch["best"]]["sha256"]
            assert hashlib.sha256((ROOT/branch["best"]).read_bytes()).hexdigest()==sha
            ref,=[k for k,v in p["metrics"].items() if isinstance(v,dict) and v.get("best_sha256")==sha]
            result=next(r for r in p["metrics"][ref]["validation"] if r["step"]==branch["best_step"])
            assert min(result["en"],result["non_en"])>.2
            parent=dict(ref=ref,sha256=sha)
            if split=="test":
                assert student["text_calibration"]=="COMPLETE"
                assert p["metrics"][student["text_calibration_ref"]]["parent"]==parent
                path="evals/text_calibration-metrics.json"
                assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==p["artifacts"][path]["sha256"]
    elif config.get("text"):
        assert config["encoder"] in [[r["name"],r["revision"]] for r in read("licenses.json")
                                     if r["role"]=="base" and r["spdx"]=="MIT"]
        assert student["training"]=="COMPLETE" and student["resume"]=="PASS"
        if launch:
            assert student.get("text") in (None,"PAUSED")
            assert config["manifest"]==p["artifacts"]["datasets/text-fit-v1/text.json"]["sha256"]
            if student.get("text")=="PAUSED":
                branch=student["text_branch"]
                ref=branch["last_training"]
                data=p["metrics"][ref]
                assert ref.rsplit("/",1)[0]!="lucasvandeweerd/veldiq-"+name
                assert hashlib.sha256((ROOT/branch["checkpoint"]).read_bytes()).hexdigest()==data["checkpoint"]
                parent=dict(ref=ref,sha256=data["checkpoint"],step=data["step"])
    elif "resume" in recipe:
        previous = recipe["resume"]
        assert read(f"configs/{previous}.json")["config"] == config
        if launch:
            branch=student["fields_branch"] if config.get("fields") else student
            assert student["fields" if config.get("fields") else "training"] == "PAUSED"
            ref = branch["last_training"]
            assert ref.rsplit("/", 1)[0] == "lucasvandeweerd/veldiq-" + previous
            data = p["metrics"][ref]
            parent = dict(step=data["step"], sha256=data["checkpoint"], ref=ref)
            path = ROOT / branch["checkpoint"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == parent["sha256"]
    if "baseline" in config:
        assert config["baseline"] in ("0.8B","2B") and config["split"] == "test"
        if launch:
            assert "COMPLETE" in [student.get("test"),student.get("joined_test")]
    elif launch and "split" in config:
        assert student["training"] == "COMPLETE" and student["resume"] == "PASS"
        best = student["best"]
        digest = hashlib.sha256((ROOT / best).read_bytes()).hexdigest()
        assert digest == p["artifacts"][best]["sha256"]
        refs = [key for key,v in p["metrics"].items() if isinstance(v,dict) and v.get("best_sha256") == digest]
        ref, = refs
        parent = dict(ref=ref,sha256=digest)
        if config.get("joined"):
            assert student["binding"] == "COMPLETE"
            for branch in branches:
                part = student[branch]
                digest = p["artifacts"][part["best"]]["sha256"]
                assert hashlib.sha256((ROOT/part["best"]).read_bytes()).hexdigest()==digest
                parent[branch]=dict(ref=part.get("best_ref",part["last_training"]),sha256=digest)
            if config["split"]!="validation":
                assert student.get("joined_validation")=="COMPLETE"
                assert p["metrics"][student["joined_validation_ref"]]["parent"]==parent
    elif config.get("temporal"):
        if launch:
            assert student["joined_test"]=="COMPLETE" and "temporal" not in student
            assert p["metrics"]["quality"]["v3"]=="FAIL"
            parent=p["metrics"][student["joined_test_ref"]]["parent"]
            for branch in branches:
                assert hashlib.sha256((ROOT/student[branch]["best"]).read_bytes()).hexdigest()==parent[branch]["sha256"]
    elif config.get("binding"):
        if launch:
            assert student["regions"]=="COMPLETE"
            det=student["region_branch"]
            digest=p["artifacts"][det["best"]]["sha256"]
            assert hashlib.sha256((ROOT / det["best"]).read_bytes()).hexdigest()==digest
            parent=dict(ref=det["last_training"],sha256=digest)
    elif config.get("regions"):
        assert student["training"] == "COMPLETE" and student["resume"] == "PASS"
    elif config.get("fields"):
        assert student["training"]=="COMPLETE" and student["resume"]=="PASS"
        if launch:
            assert (student.get("fields")=="PAUSED" if parent else "fields" not in student)
    elif config.get("route"):
        if launch:
            assert student["training"]=="COMPLETE" and student["resume"]=="PASS"
            assert "route" not in student
    elif launch and not config.get("text") and not config.get("text_eval") and not config["sanity"]:
        assert student["overfit"] == "PASS"
        if not parent:
            assert student["training"] == "PENDING"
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
    if parent:
        metadata["kernel_sources"] = [parent["ref"].rsplit("/",1)[0]]
        if config.get("joined"):
            metadata["kernel_sources"].extend(parent[k]["ref"].rsplit("/",1)[0] for k in branches)
    if "split" in config:
        assert config["split"] in ("calibration","validation","test")
        metadata["dataset_sources"] = ["lucasvandeweerd/veldiq-" + config["split"] + "-v1"]
        if config["split"] == "test" and launch and "baseline" not in config:
            calibration="joined_calibration" if config.get("joined") else "calibration"
            assert student.get(calibration) == "COMPLETE"
            assert p["metrics"][student[calibration+"_ref"]]["parent"] == parent
    elif config.get("temporal"):
        metadata["kernel_sources"]=[parent[k]["ref"].rsplit("/",1)[0] for k in branches] if parent else []
        metadata["dataset_sources"]=["lucasvandeweerd/veldiq-"+s+"-v1" for s in config["manifests"]]
    elif config.get("fields"):
        metadata["dataset_sources"]=[p["data"]["fields_fit_v3"]["ref"]]
    elif config.get("text_eval"):
        metadata["dataset_sources"]=["lucasvandeweerd/veldiq-text-"+config["text_eval"]+"-v1"]
    elif config.get("text"):
        metadata["dataset_sources"]=["lucasvandeweerd/veldiq-text-fit-v1"]
    elif config.get("regions"):
        metadata["dataset_sources"] = ["lucasvandeweerd/veldiq-regions-v1"]
    elif config.get("binding") or config.get("route") or (not config["sanity"] and not recipe.get("pause")):
        metadata["dataset_sources"].append("lucasvandeweerd/veldiq-validation-v1")
    if corrected and not config.get("fields"):
        metadata["dataset_sources"]=[ref.removesuffix("-v1")+"-v2" for ref in metadata["dataset_sources"]]
    if config.get("fields_eval") and config["split"]!="validation":
        suffix="holdout" if config["split"]=="test" else "calibration"
        assert p["artifacts"][f"datasets/fields-{suffix}-v3/fields.json"]["sha256"]==config["extra_manifest"]
        metadata["dataset_sources"].append(p["data"]["fields_"+suffix+"_v3"]["ref"])
    stop_s = recipe.get("stop_s", config["stop_s"])
    assert 0 < stop_s <= 39000 and stop_s+120 <= recipe["limit_s"] <= 39500
    source = bundle(config, stop_s, parent, recipe.get("pause"))
    assert not any(ref.startswith(slug + "/") for ref in p["active_kaggle_runs"])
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
    for item in metadata["dataset_sources"]:
        assert command("kaggle","datasets","status",item).strip() == "ready"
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
    student["dataset"] = metadata["dataset_sources"][0]
    key=job_key(config)
    student[key] = "SUBMITTED"
    write("state/quota_ledger.json",ledger)
    record(p, ["state/quota_ledger.json",f"configs/{name}.json",f"state/{name}/student.py"])
    print(ref, flush=True)


if __name__ == "__main__":
    assert sys.argv[2:] in ([], ["--launch"])
    submit(sys.argv[1], sys.argv[2:] == ["--launch"])
