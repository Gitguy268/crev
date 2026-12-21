"""Acquire the audited data subset. Recheck size and digest on restart."""
import hashlib
import json
from pathlib import Path
import subprocess
from storage import ROOT, preflight, save


def fetch(name, filename, target, size, expected=None):
    item = next(i for i in licenses if i["name"] == name)
    if item["role"] not in {"train/eval", "eval", "runtime"} or item["spdx"] not in {"CC-BY-4.0", "CC0-1.0", "MIT", "Apache-2.0"}:
        raise ValueError(name)
    url = item["url"].replace("/tree/", "/resolve/") + filename
    path = ROOT / "datasets/raw" / target
    tmp = path.with_suffix(path.suffix + ".partial")
    if target in hashes:
        if hashes[target]["url"] != url:
            raise ValueError("Source changed")
        expected = hashes[target]["sha256"]
    if not path.exists():
        preflight(size)
        subprocess.run(["curl", "-fsSL", "--proto", "=https", "--max-filesize", str(size),
                        "--max-time", "600", "--retry", "2", "-C", "-", "-o", str(tmp), url],
                       check=True)
    source = path if path.exists() else tmp
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if name == "OpenAI moderation test":
        git_blob = b"blob 477573\0" + source.read_bytes()
        if hashlib.sha1(git_blob).hexdigest() != "666c86c786bf6d415de562fbea27a1bfd37d96c9":
            raise ValueError("Unexpected moderation archive")
    if source.stat().st_size != size or (expected and digest != expected):
        raise ValueError(f"{target} failed size or hash check")
    if source == tmp:
        preflight()
        tmp.replace(path)
    hashes[target] = dict(url=url, size=size, sha256=digest, license=item["spdx"])
    save(manifest, (json.dumps(hashes, indent=2) + "\n").encode())
    print(target, size, digest, flush=True)


licenses = json.loads((ROOT / "licenses.json").read_text())
manifest = ROOT / "datasets/hashes/raw.json"
hashes = json.loads(manifest.read_text()) if manifest.exists() else {}
fetch("Roboto Regular", "", "Roboto-Regular.ttf", 515100,
      "56a45233d29f11b4dfb86d248e921939d115778f87325e7ae8cc108383d6664d")
fetch("MASSIVE 1.0", "", "massive.tar.gz", 39_500_415,
      "7df623fd2d300a4d235d6ee5bd396c9a28258d3a0ccb29abdb054506eba153f8")
fetch("OpenAI moderation test", "", "moderation.jsonl.gz", 477573)
for name, selected in [("datasets/RedCatTeam/Roboarm-v1", [f"data/chunk-000/file-{i:03d}.parquet"
                         for i in [0, 5, 10, 15, 20, 25]]),
                       ("datasets/anespo28/fincalc-nli", ["test.jsonl","train.jsonl"]),
                       ("datasets/google/civil_comments",["data/"+f for f in (
                         "test-00000-of-00001.parquet","validation-00000-of-00001.parquet",
                         "train-00000-of-00002.parquet","train-00001-of-00002.parquet")]),
                       ("datasets/timm/imet-open-access", [f"data/{s}-00000-of-{n:05d}.parquet"
                        for s, n in [("test", 8), ("validation", 8), ("train", 64)]])]:
    item = next(i for i in licenses if i["name"] == name)
    preflight()
    info = json.loads(subprocess.check_output(["curl", "-fsSL", "--max-time", "30",
        f"https://huggingface.co/api/{name}/revision/{item['revision']}?blobs=true"]))
    assert info["sha"] == item["revision"]
    for filename in selected:
        blob = next(b for b in info["siblings"] if b["rfilename"] == filename)
        fetch(name, "/" + filename, "fincalc-"+filename if name.endswith("nli")
              else ("civil-" if name.endswith("/civil_comments") else "")+Path(filename).name, blob["size"], blob.get("lfs", {}).get("sha256") or
              {"test.jsonl": "f53eaacc749f6014cb3ee157a461f0ce110ee7df1843e148767fc10e514fa258"}[filename])
