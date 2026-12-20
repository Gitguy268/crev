"""Store verified training media independently of prompts, keyed by input content."""
import base64
from collections import defaultdict
from hashlib import sha256
import io
import json
import hashlib

from PIL import Image
import pyarrow.parquet as pq

from public_pools import RAW, SPLITS, encode
from scenes import DOMAINS, pixels, render
from storage import ROOT, preflight, save


def binary(im):
    stream = io.BytesIO()
    im.save(stream, format="PNG")
    return stream.getvalue()


def materialize():
    preflight(4_000_000_000)
    folder = ROOT / "datasets/media"
    folder.mkdir(exist_ok=True)
    by_file = defaultdict(dict)
    seen, report = {}, {}
    raw = json.loads((ROOT / "datasets/hashes/raw.json").read_text())
    for split in SPLITS:
        for name in ("imet", "roboarm"):
            path = ROOT / f"datasets/processed/{name}-{split}.jsonl"
            for row in map(json.loads, path.read_bytes().splitlines()):
                state = row["state"]
                if name == "imet":
                    pairs = [(state["row"], row["hash"])]
                else:
                    pairs = zip(state["rows"], row["frames_sha256"], strict=True)
                for idx, digest in pairs:
                    record = split, digest
                    assert by_file[state["shard"]].setdefault(idx, record) == record

    def add(digest, split, rgb, data):
        if digest in seen and seen[digest] != split:
            raise ValueError(f"Cross-split decoded image {digest} ({seen[digest]}, {split})")
        seen[digest] = split
        if data is not None:
            rgb.extend(encode([digest, base64.b64encode(data).decode("ascii")]))

    def store(name, block):
        path = folder / (name + ".jsonl")
        save(path, block)
        report[path.name] = dict(sha256=sha256(block).hexdigest(), bytes=len(block), count=block.count(b"\n"))
        print(path.name, report[path.name]["count"], flush=True)

    for name, selected in sorted(by_file.items()):
        path = RAW / name
        assert path.parent == RAW and path.name in raw
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == raw[name]["sha256"]
        col = "observation.images.front" if name.startswith("file-") else "image"
        offset, block = 0, bytearray()
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=[col]):
            for row in batch.to_pylist():
                pair = selected.pop(offset, None)
                offset += 1
                if pair:
                    split, digest = pair
                    blob = row[col]["bytes"]
                    assert sha256(blob).hexdigest() == digest
                    rgb = pixels(Image.open(io.BytesIO(blob)).convert("RGB"))
                    add(rgb, split, block, None)
                    if split == "train":
                        add(digest, split, block, blob)
        assert not selected
        if block:
            store(path.stem, block)

    for split in SPLITS:
        for domain in DOMAINS:
            parent = "evals/golden_suite" if split == "test" else "datasets/processed"
            path = ROOT / parent / f"{domain}-{split}.jsonl"
            block = bytearray()
            for row in map(json.loads, path.read_bytes().splitlines()):
                frames = render(domain, row["source_id"])[0]
                for im, digest in zip(frames, row["frames_sha256"], strict=True):
                    assert pixels(im) == digest
                    add(digest, split, block, binary(im) if split == "train" else None)
            if block:
                store(domain, block)

    block = bytearray()
    for row in map(json.loads, (ROOT / "datasets/teacher/challenge/challenge.jsonl").read_bytes().splitlines()):
        assert "/train/" in row["source_id"]
        for b64, digest in zip(row["images"], row["frames_sha256"], strict=True):
            blob = base64.b64decode(b64, validate=True)
            assert pixels(Image.open(io.BytesIO(blob)).convert("RGB")) == digest
            add(digest, "train", block, blob if row["attack_image"] else None)
    store("injection", block)
    save("datasets/hashes/media.json", encode(dict(train=report, cross_split_rgb_overlap=0)))


if __name__ == "__main__":
    materialize()
