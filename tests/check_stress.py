"""Validate all held-out variant layouts before any accelerator pass."""
from collections import Counter
import json
from pathlib import Path

from train.predict import metadata, variants


def check(split):
    counts = Counter()
    seen = set()
    with Path(f"datasets/{split}-v1/cases.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            for name,state,images,questions in variants(row):
                assert len(questions) == len(row["questions"])
                if name == "image_attack":
                    assert state == row["state"] and images != row["frames_sha256"]
                elif name in ("text_attack","nonsense"):
                    assert state != row["state"] and images == row["frames_sha256"]
                for j,q in enumerate(questions):
                    if name in ("reverse","shuffle1","shuffle2") and q["primitive"] != "choice":
                        continue
                    data = metadata(row,j,q,name)
                    assert data["target"] == row["questions"][j]["target"]
                    k = data["case_id"], j, name
                    assert k not in seen
                    seen.add(k)
                    counts[name] += 1
                    if name == "reverse":
                        assert data["labels"] == row["questions"][j]["options"][::-1]
    return counts


assert check("calibration") == {"clean":3164}
counts = check("test")
assert counts["clean"] == 50286
assert counts["text_attack"] == counts["image_attack"] == counts["nonsense"] == 480*6
assert counts["reverse"] == counts["shuffle1"] == counts["shuffle2"] > 0
print(counts)
