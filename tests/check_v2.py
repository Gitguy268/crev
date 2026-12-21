"""Verify the recovery DAG before submitting corrected jobs."""
from resume_data import ROOT,read,job_key
from submit_student import submit
from watch_student import advance_corrected

p=read("state/progress.json")
assert p["metrics"]["motion_audit"]["student_v1"]=="QUARANTINED"
assert p["student_v2"]["binding_branch"]==p["student"]["binding_branch"]
assert read("configs/v2-start-05b.json")["config"]==read("configs/v2-train-05b.json")["config"]
for name in ("sanity","start","train","route","joined-validation","joined-calibration","joined-test"):
    stem=f"v2-{name}-05b"
    submit(stem,False)
    meta=read(f"state/{stem}/kernel-metadata.json")
    assert meta["is_private"] and meta["enable_gpu"] and meta["machine_shape"]=="NvidiaTeslaT4"
    assert all(name.endswith("-v2") for name in meta["dataset_sources"])
    source=(ROOT/f"state/{stem}/student.py").read_text()
    assert source.index("nvidia-smi")<source.index("import torch")
    assert ".generate(" not in source and "from train." not in source
assert advance_corrected({"student_v2":{"overfit":"FAILED"}}) is False
print("Verified isolated v2 datasets, startup checks and overfit failure stop.")
