"""Audit all prompt layouts from the exact packaged inputs, without running a model."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import subprocess

from PIL import Image
from tokenizers import Tokenizer
from resume_data import preflight, read, ROOT
from submit_student import bundle
from train.fit import read_inputs
from train.model import BASE, REVISION, queries, tiles


def check():
    config = read("configs/start-05b.json")["config"]
    assert config == read("configs/train-05b.json")["config"]
    assert any(r["name"] == BASE and r["revision"] == REVISION and r["spdx"] == "Apache-2.0"
               for r in read("licenses.json"))
    preflight(50_000_000)
    vocab = subprocess.check_output(["curl","-fsSL","--max-time","60",
                     f"https://huggingface.co/{BASE}/resolve/{REVISION}/tokenizer.json"])
    assert hashlib.sha256(vocab).hexdigest() == config["vocab_sha256"]
    tokenizer = Tokenizer.from_str(vocab.decode())
    for name in ("sanity-05b","start-05b","train-05b"):
        recipe = read(f"configs/{name}.json")
        code = bundle(recipe["config"],recipe.get("stop_s",recipe["config"]["stop_s"]))
        assert code.index(b"nvidia-smi") < code.index(b"import torch") < code.index(b"from transformers")
        assert b"from train." not in code and b".generate(" not in code
    lengths = Counter()
    groups = set()
    for split, key, total in [("train","manifest",8160),("validation","validation",851)]:
        rows, media = read_inputs(ROOT / f"datasets/{split if split != 'train' else 'student'}-v1",
                                  config[key], split)
        assert len(rows) == total
        if split == "validation":
            assert groups.isdisjoint(row["source_id"] for row in rows)
        for row in rows:
            groups.add(row["source_id"])
            prompts = [s for q in row["questions"] for s in queries(q, split == "train")]
            for q in row["questions"]:
                clean = {k:v for k,v in q.items() if k not in ("target","teacher","weight","task","permutation")}
                assert queries(q,False) == queries(clean,False)
                if q["primitive"] == "choice":
                    assert queries(q,False)[::-1] == queries(dict(q,options=q["options"][::-1]),False)
                    if split == "train":
                        n = len(q["options"])
                        assert sorted(queries(q,True)[n:]) == sorted(queries(q,False))
            lengths["rows"] = max(lengths["rows"],len(prompts)+1)
            lengths["query"] = max(lengths["query"],*(len(tokenizer.encode(s,add_special_tokens=False).ids)
                                                      for s in prompts))
            length = len(tokenizer.encode("State\n"+row["state"],add_special_tokens=False).ids)
            for i, digest in enumerate(row["frames_sha256"]):
                with Image.open(io.BytesIO(media[digest])) as im:
                    for label,_ in tiles(im):
                        length += 64+len(tokenizer.encode(f"\nFrame {i+1} {label}\n",add_special_tokens=False).ids)
            lengths["state"] = max(lengths["state"],length)
        print(split,total,dict(lengths),flush=True)
    assert max(lengths.values()) <= 1024


if __name__ == "__main__":
    check()
