"""Audit the full text pools and isolate development, calibration and test data."""
from collections import Counter
import hashlib
import json

import pyarrow.parquet as pq

from public_pools import key, encode, SPLITS
from resume_data import preflight, read, record, ROOT, save, write

ATTRIBUTES = ["toxicity","severe_toxicity","obscene","threat","insult","identity_attack","sexual_explicit"]


def build():
    preflight(1_200_000_000)
    existing=set()
    ids={}
    files=read("datasets/hashes/manifest.json")["sha256"]
    seen=set()
    counts=Counter()
    buffers={split:bytearray() for split in SPLITS}
    labels=read("datasets/processed/intents.json")
    assert len(set(labels))==len(labels)==60
    for name,digest in sorted(files.items()):
        if not name.startswith("datasets/processed/") or not name.endswith(".jsonl"):
            continue
        blob=(ROOT/name).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==digest
        for r in map(json.loads,blob.splitlines()):
            if isinstance(r.get("state"),str):
                existing.add(key(r["state"]))
            if "/massive-" in name:
                split=name.split("-")[-1].split(".")[0]
                assert ids.setdefault(r["source_id"],split)==split
                assert r["hash"]==key(r["state"]) and r["hash"] not in seen
                seen.add(r["hash"])
                counts[split+"/intent/"+r["lang"]]+=1
                buffers[split].extend(encode([r["state"],r["lang"],labels.index(r["target"])]))
    assert len(seen)==119685+11141+10538+32201
    for path in [ROOT/"datasets/processed/curriculum.jsonl"]+[ROOT/f"datasets/{s}-v1/cases.jsonl" for s in SPLITS[:-1]]:
        with path.open() as stream:
            for r in map(json.loads,stream):
                existing.add(key(r["state"]))
    hashes=read("datasets/hashes/raw.json")
    for part in ("test","validation","train"):
        paths=sorted((ROOT/"datasets/raw").glob(f"civil-{part}-*.parquet"))
        assert len(paths)==(2 if part=="train" else 1)
        for path in paths:
            with path.open("rb") as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==hashes[path.name]["sha256"]
            for batch in pq.ParquetFile(path).iter_batches(batch_size=4096,columns=["text",*ATTRIBUTES]):
                for text,*targets in zip(*[c.to_pylist() for c in batch.columns],strict=True):
                    h=key(text)
                    if not text.strip() or h in existing or h in seen:
                        reason="existing" if h in existing else "duplicate_or_empty"
                        counts[part+"/excluded/"+reason]+=1
                        continue
                    seen.add(h)
                    if part=="train" and int(h[:8],16)%12:
                        counts["train/unsampled"]+=1
                        continue
                    split="calibration" if part=="validation" and int(h[0],16)%2 else part
                    assert len(targets)==7 and all(0<=v<=1 for v in targets)
                    counts[split+"/civil"]+=1
                    buffers[split].extend(encode([text,"en",targets]))
    artifacts=[]
    for splits,suffix in [(("train","validation"),"fit"),(("calibration",),"calibration"),(("test",),"test")]:
        title=f"Veldiq Text {suffix.title()} V1"
        folder=ROOT/"datasets"/title.lower().replace(" ","-").removeprefix("veldiq-")
        preflight(sum(len(buffers[s]) for s in splits))
        folder.mkdir(exist_ok=True)
        checks={}
        for s in splits:
            path=folder/(s+".jsonl")
            save(path,buffers[s])
            checks[path.name]=hashlib.sha256(buffers[s]).hexdigest()
            artifacts.append(path.relative_to(ROOT))
        for name in ("NOTICE","LICENSE","licenses.json"):
            save(folder/name,(ROOT/name).read_bytes())
        write(folder/"text.json",dict(files=checks,intents=labels,attributes=ATTRIBUTES))
        write(folder/"dataset-metadata.json",dict(title=title,id="lucasvandeweerd/veldiq-"+folder.name,
              licenses=[dict(name="other")],description="MASSIVE 1.0 intent utterances under CC BY 4.0 and Civil Comments under CC0. See NOTICE for attribution."))
        assert {f.name for f in folder.iterdir()}==set(checks)|{"NOTICE","licenses.json","LICENSE","text.json","dataset-metadata.json"}
        artifacts.append((folder/"text.json").relative_to(ROOT))
        print(suffix,hashlib.sha256((folder/"text.json").read_bytes()).hexdigest())
    assert all(counts[s+"/civil"]>30000 for s in SPLITS)
    print(dict(counts))
    report=dict(counts=counts,unique_normalized_hashes=len(seen),cross_split_duplicates_retained=0)
    write("datasets/hashes/text.json",report)
    p=read("state/progress.json")
    p["data"]["text"]=report
    record(p,[*artifacts,"datasets/hashes/text.json"])


if __name__=="__main__":
    build()
