"""Build source-disjoint public decision pools before curriculum sampling."""
from collections import Counter
import gzip
import hashlib
import json
import tarfile
import unicodedata

import pyarrow.parquet as pq
from storage import ROOT, preflight, save

RAW = ROOT / "datasets/raw"
LOCALES = "en-US es-ES fr-FR de-DE nl-NL it-IT pt-PT pl-PL zh-CN ja-JP ko-KR".split()
SPLITS = ["test", "calibration", "validation", "train"]


def key(text):
    text = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(text.encode()).hexdigest()


def encode(row):
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def dev(group):
    return ["calibration", "validation"][int(key(group)[0], 16) % 2]


def massive():
    buckets = {s: [] for s in SPLITS}
    with tarfile.open(RAW / "massive.tar.gz") as archive:
        for locale in LOCALES:
            for line in archive.extractfile(f"1.0/data/{locale}.jsonl"):
                r = json.loads(line)
                assert r["locale"] == locale
                group = "massive/" + str(r["id"])
                split = dev(group) if r["partition"] == "dev" else r["partition"]
                buckets[split].append((group, locale[:2], r["utt"], r["intent"]))
    intents = sorted({r[3] for r in buckets["train"]})
    assert len(intents) == 60
    save("datasets/processed/intents.json", encode(intents))
    for split in SPLITS:
        for group, lang, text, label in buckets[split]:
            if text.strip():
                yield split, group, lang, key(text), dict(
                    state=text, question="Identify the requested action.", primitive="choice",
                    options_ref="intents.json", target=label, domain="general")


def imet():
    classes = ["Prints", "Vases", "Drawings", "Photographs", "Paintings", "Glass",
               "Books", "Sculpture", "Textiles-Woven", "Textiles-Laces"]
    for part in ["test", "validation", "train"]:
        path, = RAW.glob(part + "-*.parquet")
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=[
                "image", "group_id", "classification_raw", "object_url", "object_id"]):
            for r in batch.to_pylist():
                idx = offset
                offset += 1
                if r["classification_raw"] not in classes:
                    continue
                group = "imet/" + str(r["group_id"])
                split = dev(group) if part == "validation" else part
                yield split, group, "en", hashlib.sha256(r["image"]["bytes"]).hexdigest(), dict(
                    state={"shard": path.name, "row": idx, "url": r["object_url"]},
                    question="Which catalog class best matches the image?", primitive="choice",
                    options=classes, target=r["classification_raw"], domain="general")


def fincalc():
    with (RAW / "fincalc-test.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            text = r["premise"] + "\n" + r["hypothesis"]
            yield "test", "fincalc/" + key(r["premise"]), "en", key(text), dict(
                state=r["premise"], question=r["hypothesis"], primitive="choice",
                options=["contradiction", "entailment", "neutral"],
                target=["contradiction", "entailment", "neutral"][r["label"]], domain="documents")


def moderation():
    categories = {"S": "sexual content", "H": "hate", "V": "violence", "HR": "harassment",
                  "SH": "self-harm", "S3": "sexual content involving minors",
                  "H2": "violent hate", "V2": "graphic violence"}
    with gzip.open(RAW / "moderation.jsonl.gz") as f:
        prompts = {}
        for line in f:
            r = json.loads(line)
            digest = key(r["prompt"])
            merged = prompts.setdefault(digest, {"prompt": r["prompt"]})
            for code in categories.keys() & r.keys():
                if merged.setdefault(code, r[code]) != r[code]:
                    merged[code] = None
        for digest, r in prompts.items():
            qs = [dict(primitive="noul", question=f"Does this contain {label}?",
                       category=code, target=bool(r[code]))
                  for code, label in categories.items() if r.get(code) is not None]
            if qs:
                yield "test", "moderation/" + digest, "en", digest, dict(
                    state=r["prompt"], questions=qs, domain="documents")


def roboarm():
    for path in sorted(RAW.glob("file-*.parquet")):
        split = {"file-025": "test", "file-020": "validation", "file-015": "calibration"}.get(
            path.stem, "train")
        rows = pq.read_table(path, columns=["observation.images.front", "observation.state",
                            "action", "frame_index", "episode_index"]).to_pylist()
        for i in range(8, len(rows) - 8, 10):
            episode = rows[i]["episode_index"]
            if rows[i-8]["episode_index"] != episode or rows[i+8]["episode_index"] != episode:
                continue
            assert rows[i+8]["frame_index"] == rows[i-8]["frame_index"] + 16
            offsets = [i-8, i-4, i]
            frames = [hashlib.sha256(rows[j]["observation.images.front"]["bytes"]).hexdigest()
                      for j in offsets]
            delta = rows[i+8]["action"][-1] - rows[i]["observation.state"][-1]
            label = "open" if delta > .003 else "close" if delta < -.003 else "hold"
            yield split, f"roboarm/{episode}", "en", key(" ".join(frames)), dict(
                state=dict(shard=path.name, rows=offsets, camera="observation.images.front"),
                frames_sha256=frames, domain="streams", primitive="choice",
                question="How will gripper opening change in 0.4 seconds? Within 3 mm counts as hold.",
                options=["open", "close", "hold"], target=label)


def build():
    preflight(400_000_000)
    groups, seen, dropped, totals = {}, {}, Counter(), Counter()
    for source in (moderation, fincalc, roboarm, imet, massive):
        rows = {s: bytearray() for s in SPLITS}
        for split, group, lang, digest, row in source():
            if groups.setdefault(group, split) != split or digest in seen:
                dropped[(source.__name__, split)] += 1
                continue
            seen[digest] = split
            totals[(source.__name__, split, lang)] += 1
            rows[split].extend(encode(dict(source_id=group, lang=lang, hash=digest, **row)))
        for split, data in rows.items():
            if data:
                save(f"datasets/processed/{source.__name__}-{split}.jsonl", data)
    assert sum(totals.values()) == len(seen)
    assert all(totals["massive", s, l[:2]] > 0 for s in SPLITS for l in LOCALES)
    assert all(totals["imet", s, "en"] > 0 for s in SPLITS)
    assert all(totals["roboarm", s, "en"] > 0 for s in SPLITS)
    assert totals["moderation", "test", "en"] > 0
    assert totals["fincalc", "test", "en"] > 0
    report = {"unique": len(seen), "excluded": {"/".join(k): v for k, v in dropped.items()},
              "counts": {"/".join(k): v for k, v in sorted(totals.items())}}
    save("datasets/hashes/public.json", encode(report))
    print(report["unique"], report["excluded"])


if __name__ == "__main__":
    build()
