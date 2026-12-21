"""Confirm that v2 changes only the reversed motion labels and affected soft targets."""
import hashlib
import json
from resume_data import ROOT,read

def check():
    for split,n in [("student",1040),("validation",60),("calibration",60),("test",120)]:
        manifest="inputs.json" if split=="student" else split+".json"
        name="curriculum.jsonl" if split=="student" else "cases.jsonl"
        folders=[ROOT/"datasets"/f"{split}-v{v}" for v in (1,2)]
        old,new=[read(folder/manifest) for folder in folders]
        assert old.keys()==new.keys()
        assert all(old[k]==new[k] for k in old if k.endswith(".jsonl") and k!=name)
        for k,digest in new.items():
            with (folders[1]/k).open("rb") as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==digest
        count=0
        with (folders[0]/name).open() as a,(folders[1]/name).open() as b:
            for x,y in zip(map(json.loads,a),map(json.loads,b),strict=True):
                if x==y:
                    continue
                assert x["source_id"].startswith("v1/streams/")
                for q,r in zip(x["questions"],y["questions"],strict=True):
                    if q!=r:
                        assert {q["target"],r["target"]}=={"left","right"}
                        assert set(q["options"])=={"left","right"}
                        for key in ("target","teacher"):
                            q.pop(key,None)
                            r.pop(key,None)
                        count+=1
                assert x==y
        assert count==n
        print(split,count)
    current=read("datasets/hashes/manifest.json")
    assert current["split_hash_overlap"]==current["split_group_overlap"]==0
    assert read("datasets/hashes/media.json")["cross_split_rgb_overlap"]==0
    assert read("datasets/hashes/curriculum.json")["teacher"]==422
    assert read("logs/quality.json")["sample"]["n"]==100


if __name__=="__main__":
    check()
