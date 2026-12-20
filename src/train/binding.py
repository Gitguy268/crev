"""Join literal numeric references to region evidence without decoding text."""
import re
import torch
from torch import nn
from torch.nn import functional as F
from train.region_fit import region_matches


def query_codes(q):
    kind=q["primitive"]
    if kind=="score":
        return None
    if kind=="choice":
        codes=q["options"]
        if not all(re.fullmatch("[0-9]{1,6}",x) for x in codes):
            return None
    else:
        codes=re.findall("[0-9]+",q["question"])
        if len(codes)!=1 or len(codes[0])>6:
            return None
    return [list(map(int,x))+[10]*(6-len(x)) for x in codes]


def binding_inputs(questions):
    markers,chars,indices=[],[],[]
    for i,q in enumerate(questions):
        codes=query_codes(q)
        if codes is None:
            continue
        prompt=re.sub("[0-9]+","#",q["question"])
        text=(q["primitive"]+" "+prompt).encode()
        # Byte histogram gives the router script and wording cues, never the ID.
        counts=[0.]*256
        for b in text:
            counts[b]+=1.
        for code in codes:
            markers.append(code)
            chars.append(counts)
        indices.append((i,len(markers)-len(codes),len(markers)))
    return markers,chars,indices


def evidence(detections,codes):
    obj,boxes,highlight,chars=detections
    match=region_matches(obj,chars,codes.expand(len(obj),-1,-1))
    value,pick=match.max(2)
    chosen=boxes.gather(1,pick[...,None].expand(-1,-1,4))
    active=(match+F.logsigmoid(highlight[:,None])).amax(-1)
    inactive=(match+F.logsigmoid(-highlight[:,None])).amax(-1)
    features=torch.stack((value,active,inactive),-1).clamp_min(-20)
    return torch.cat((features[0],features[-1]),-1),chosen[-1]


class RegionBinding(nn.Module):
    def __init__(self):
        super().__init__()
        self.prompt=nn.Sequential(nn.Linear(256,32),nn.GELU(),nn.Linear(32,16))
        self.fusion=nn.Sequential(nn.Linear(22,48),nn.GELU(),nn.Linear(48,1))

    def forward(self, visuals, characters):
        q=self.prompt(F.normalize(characters,dim=-1))
        return self.fusion(torch.cat([visuals,q],-1)).squeeze(-1)


@torch.no_grad()
def bind(router,detections,questions,base):
    codes,text,spans=binding_inputs(questions)
    if not codes:
        return base
    device=detections[0].device
    vis,rects=evidence(detections,torch.tensor(codes,device=device))
    values=router(vis,torch.tensor(text,device=device)).tolist()
    results=list(base)
    for i,a,b in spans:
        kind=questions[i]["primitive"]
        if kind=="choice":
            results[i]=dict(logits=values[a:b])
        else:
            results[i]=dict(logits=[0.,values[a]])
            if kind=="box":
                results[i]["box"]=dict(zip(("left","top","right","bottom"),rects[a].tolist()))
    return results
