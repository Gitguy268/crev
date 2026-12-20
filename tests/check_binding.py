"""Check balanced positive and missing queries against original training annotations."""
from collections import Counter
import json
from pathlib import Path
import torch

from train.binding import RegionBinding,binding_inputs,query_codes
from train.binding_fit import paired_questions

counts=Counter()
n=0
for row in map(json.loads,Path("datasets/processed/curriculum.jsonl").read_bytes().splitlines()):
    if len(row["questions"])!=5:
        continue
    qs=paired_questions(row)
    for q in qs:
        kind=q["primitive"]
        if kind in {"noul","box"}:
            code=query_codes(q)[0]
            text="".join(str(x) for x in code if x!=10)
            present=text in row["questions"][1]["options"]
            assert present == bool(q["target"])
            counts[row["lang"],kind,present]+=1
    markers,chars,indices=binding_inputs(qs)
    n+=len(indices)
    assert len(chars)==len(markers)
    assert sorted(i for _,a,b in indices for i in range(a,b))==list(range(len(chars)))
assert len(counts)==44 and all(v==counts[k,t,not y] for (k,t,y),v in counts.items())
assert n==21000
with torch.device("meta"):
    model=RegionBinding()
    params=sum(p.numel() for p in model.parameters())
    assert model(torch.empty(5,6),torch.empty(5,256)).shape==(5,)
print(n,params,len(counts))
