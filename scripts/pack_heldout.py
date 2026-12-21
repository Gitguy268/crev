"""Construct one held-out split for Kaggle. Validation and calibration are separate from test."""
import base64
from collections import Counter, defaultdict
import hashlib
import json
import subprocess
import random
import sys

import pyarrow.parquet as pq

from materialize import binary
from public_pools import LOCALES, RAW, encode
from resume_data import preflight, read, record, ROOT, save, write
from scenes import DOMAINS, pixels, render


def build(split):
    assert split in ("validation","calibration","test")
    p = read("state/progress.json")
    assert p["gates"][0]=="PASS" and p["gates"][1] in ("PASS","RECHECK")
    preflight(2_000_000_000)
    folder = ROOT / f"datasets/{split}-v2"
    folder.mkdir(exist_ok=True)
    manifest = read("datasets/hashes/manifest.json")["sha256"]
    raw = read("datasets/hashes/raw.json")
    hashes, counts, rows = {}, Counter(), []
    requested = defaultdict(dict)
    rng = random.Random("held-out-v1/" + split)
    processed = "datasets/processed"
    parent = "evals/golden_suite" if split == "test" else processed
    intents = read(f"{processed}/intents.json")
    assert len(intents) == len(set(intents)) == 60

    def records(path):
        data = (ROOT / path).read_bytes()
        assert hashlib.sha256(data).hexdigest() == manifest[path]
        return list(map(json.loads, data.splitlines()))

    def store(name, data):
        save(folder / name, data)
        hashes[name] = hashlib.sha256(data).hexdigest()

    def frame(block, key, blob):
        block.extend(encode([key, base64.b64encode(blob).decode()]))

    def append(row, source):
        row.update(source=source, split=split, case_id=f"{split}/{len(rows)}")
        rows.append(row)
        counts[source] += 1

    presence = {r["source_id"]:r for r in records(f"{parent}/presence-{split}.jsonl")}
    stress = {r["source_id"]:r for r in records(f"{parent}/stress.jsonl")} if split == "test" else {}
    for domain in DOMAINS:
        blob = bytearray()
        for row in records(f"{parent}/{domain}-{split}.jsonl"):
            group = row["source_id"]
            pair = presence.pop(group)["questions"]
            absent, = [q for q in pair if not q["present"]]
            row["questions"].extend([row.pop("auxiliary"), absent])
            row["state"] = ""
            for im, key in zip(render(domain,group)[0],row["frames_sha256"],strict=True):
                assert pixels(im) == key
                frame(blob, key, binary(im))
            if split == "test":
                attack = row["stress"] = stress.pop(group)
                frames = render(domain, group, True, attack["decoy"])[0]
                for im, key in zip(frames, attack["injected_frames_sha256"], strict=True):
                    assert pixels(im) == key
                    frame(blob, key, binary(im))
            append(row, "scenes")
        store(domain+".jsonl",blob)
    assert not presence and not stress

    sources = ["massive", "imet", "roboarm"] + ["routes-"+d for d in DOMAINS[1:]]
    if split == "test":
        sources.extend(["moderation", "fincalc"])
    for src in sources:
        pool = records(f"{processed}/{src}-{split}.jsonl")
        if src == "massive" and split != "test":
            per_lang = 20 if split == "validation" else 60
            pool = [r for lang in LOCALES for r in rng.sample([x for x in pool if x["lang"] == lang[:2]], per_lang)]
        if src == "imet" and split == "validation":
            pool = rng.sample(pool, 100)
        for row in pool:
            if src == "massive":
                row["options"] = intents
            if src == "imet":
                row["frames_sha256"] = [row["hash"]]
            keys = row.get("frames_sha256", [])
            if keys:
                state = row["state"]
                ids = [state["row"]] if src == "imet" else state["rows"]
                for idx, key in zip(ids, keys, strict=True):
                    assert requested[state["shard"]].setdefault(idx, key) == key
            if "questions" not in row:
                row["questions"] = [{k: row[k] for k in ("question","primitive","target","options") if k in row}]
            append(dict(source_id=row["source_id"], domain=row["domain"], lang=row["lang"],
                        state="" if keys else row["state"], frames_sha256=keys, questions=row["questions"]), src)
    for name, wanted in requested.items():
        path = RAW / name
        assert path.parent == RAW
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == raw[name]["sha256"]
        col = "image" if not name.startswith("file-") else "observation.images.front"
        block, offset = bytearray(), 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=[col]):
            for row in batch.to_pylist():
                key = wanted.pop(offset, None)
                offset += 1
                if key:
                    data = row[col]["bytes"]
                    assert hashlib.sha256(data).hexdigest() == key
                    frame(block, key, data)
        assert not wanted
        store(path.stem+".jsonl",block)
    train = {json.loads(r)["source_id"] for r in (ROOT / "datasets/processed/curriculum.jsonl").read_bytes().splitlines()}
    assert train.isdisjoint(r["source_id"] for r in rows)
    store("cases.jsonl", b"".join(map(encode, rows)))
    for name in ["NOTICE","LICENSE","licenses.json"]:
        store(name,subprocess.check_output(["git","show",f"fed748b:{name}"],cwd=ROOT))
    write(folder / f"{split}.json",hashes)
    write(folder / "dataset-metadata.json",dict(title=f"Veldiq {split.title()} V2",
          id=f"lucasvandeweerd/veldiq-{split}-v2",licenses=[dict(name="other")],
          description="Private evaluation only. See NOTICE and licenses.json for attribution and original terms."))
    assert {x.name for x in folder.iterdir()} == set(hashes) | {f"{split}.json","dataset-metadata.json"}
    path = f"datasets/{split}-v2/{split}.json"
    p["data"][split+"_pack"] = counts
    record(p,[path])
    print(counts,p["artifacts"][path])


if __name__ == "__main__":
    build(sys.argv[1])
