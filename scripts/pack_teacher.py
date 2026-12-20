"""Sample training scenes only. Store lossless frames for reproducible teacher input."""
import base64
import hashlib
import io
import json
import random

from scenes import DOMAINS, encode, pixels, render
from storage import ROOT, preflight, save


def pack():
    folder = ROOT / "datasets/teacher/pilot"
    preflight(300_000_000)
    folder.mkdir(exist_ok=True)
    rng = random.Random(487183)
    data = bytearray()
    for domain in DOMAINS:
        shard = ROOT / f"datasets/processed/{domain}-train.jsonl"
        rows = [json.loads(line) for line in shard.read_bytes().splitlines()]
        for row in rng.sample(rows, 32):
            row.pop("auxiliary")
            seed = row["source_id"]
            assert seed.startswith(f"v1/{domain}/train/")
            images = render(domain, seed)[0]
            assert [pixels(im) for im in images] == row["frames_sha256"]
            row["images"] = []
            for im in images:
                stream = io.BytesIO()
                im.save(stream, format="PNG")
                row["images"].append(base64.b64encode(stream.getvalue()).decode())
            data.extend(encode(row))
    assert len(data.splitlines()) == 128
    save(folder / "pilot.jsonl", data)
    save(folder / "LICENSE.txt", (ROOT / "LICENSE").read_bytes())
    save(folder / "dataset-metadata.json", encode(dict(
        title="Veldiq scene pilot", id="lucasvandeweerd/veldiq-scene-pilot",
        licenses=[{"name": "other"}], description="Original MIT licensed procedural training scenes. See LICENSE.txt.")))
    print(len(data), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    pack()
