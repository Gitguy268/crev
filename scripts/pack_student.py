"""Stage only the training questions and referenced images for a private Kaggle dataset."""
import hashlib
import json
import subprocess

from resume_data import preflight, read, record, ROOT, save, write

p = read("state/progress.json")
assert p["gates"][0]=="PASS" and p["gates"][1] in ("PASS","RECHECK")
folder = ROOT / "datasets/student-v2"
preflight(1_100_000_000)
folder.mkdir(exist_ok=True)
manifest = {}


def add(name, blob):
    save(folder / name, blob)
    manifest[name] = hashlib.sha256(blob).hexdigest()


rows = (ROOT / "datasets/processed/curriculum.jsonl").read_bytes()
assert hashlib.sha256(rows).hexdigest()=="d5201d60f8ca217bee52e6139bad8a679ea5b161b8e451e2603f5472aaf6707f"
assert hashlib.sha256(rows).hexdigest() == read("datasets/hashes/curriculum.json")["sha256"]
add("curriculum.jsonl", rows)
missing = {d for line in rows.splitlines() for d in json.loads(line)["frames_sha256"]}
media = read("datasets/hashes/media.json")
assert media["cross_split_rgb_overlap"] == 0
for name, meta in media["train"].items():
    path = ROOT / "datasets/media" / name
    assert path.parent == ROOT / "datasets/media"
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == meta["sha256"]
        f.seek(0)
        data = bytearray()
        for line in f:
            key, _ = json.loads(line)
            if key in missing:
                missing.remove(key)
                data.extend(line)
        if data:
            add(name, data)
assert not missing
for name in ["NOTICE", "LICENSE", "licenses.json"]:
    add(name, subprocess.check_output(["git","show",f"fed748b:{name}"],cwd=ROOT))
write(folder / "inputs.json", manifest)
dataset = "lucasvandeweerd/veldiq-student-v2"
write(folder / "dataset-metadata.json", dict(title="Veldiq Student V2", id=dataset,
      licenses=[dict(name="other")], description="Private training subset. Source terms and attribution in licenses.json and NOTICE."))
assert {f.name for f in folder.iterdir()} == set(manifest) | {"dataset-metadata.json", "inputs.json"}
record(p, ["datasets/student-v2/inputs.json"])
print(dataset, p["artifacts"]["datasets/student-v2/inputs.json"], flush=True)
