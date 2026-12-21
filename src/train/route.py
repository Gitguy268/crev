"""Option-isolated features for structured action selection and numeric comparisons."""
import hashlib
import math
import re
from decimal import Decimal
import torch
from torch import nn


def words(s):
    v=[0.]*128
    for word in re.findall(r"[^\W\d_]+",s.casefold()):
        v[hashlib.sha256(word.encode()).digest()[0]%128]=1.
    return v


def route_inputs(state,q):
    if q["primitive"]!="choice" or q.get("descriptions"):
        return None
    opts=q["options"]
    if not 2<=len(opts)<=255 or len(set(opts))!=len(opts):
        return None
    links={}
    for line in state.splitlines():
        m=re.fullmatch(r"\s*\[(\d{1,9})\]\s+(.+)",line)
        if m:
            if m[1] in links:
                return None
            links[m[1]]=m[2]
    numbers=re.findall(r"(?<![\d.])[+-]?[0-9]{1,12}(?:\.[0-9]{1,4})?(?!\d)",state)
    units=re.findall(r"\b(?:USD|EUR|GBP|JPY|CAD|CNY)\b",state)
    coordinates=re.findall(r"\(\s*[+-]?\d+\s*,\s*[+-]?\d+\s*\)",state)
    if links:
        if sum(bool(re.fullmatch(r"\w+ (\d{1,9})",o)) for o in opts)<len(opts)-1:
            return None
        values=[]
    elif len(numbers)==4 and len(coordinates)==2:
        values=list(map(Decimal,numbers))
    elif len(numbers)==2 and len(units)==2 and units[0]==units[1]:
        values=list(map(Decimal,numbers))
    else:
        return None
    numeric=[]
    for i in range(4):
        for j in range(i):
            delta=float(values[i]-values[j]) if i<len(values) else 0.
            numeric.extend([math.tanh(100*delta),math.tanh(delta),math.log1p(abs(delta))])
    query=words(q["question"])
    result=[]
    for option in opts:
        ids=re.findall("[0-9]+",option)
        row=links.get(ids[0],"") if len(ids)==1 else ""
        result.append(query+words(option)+words(row)+[float(bool(row))]+numeric)
    return result


class RouteHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(403,96),nn.GELU(),nn.Linear(96,64),nn.GELU())
        self.rank=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))

    def forward(self,x,valid):
        v=self.encode(x)
        pool=v.masked_fill(~valid.unsqueeze(-1),-1e4).amax(1,keepdim=True)
        return self.rank(torch.cat([v,pool.expand_as(v)],-1)).squeeze(-1).masked_fill(~valid,-1e4)
