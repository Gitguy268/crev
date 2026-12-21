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


def evidence(detections,codes,temporal=None):
    obj,boxes,highlight,chars=detections
    match=region_matches(obj,chars,codes.expand(len(obj),-1,-1))
    value,pick=match.max(2)
    chosen=boxes.gather(1,pick[...,None].expand(-1,-1,4))
    active=(match+F.logsigmoid(highlight[:,None])).amax(-1)
    inactive=(match+F.logsigmoid(-highlight[:,None])).amax(-1)
    features=torch.stack((value,active,inactive),-1).clamp_min(-20)
    combined=torch.cat((features[0],features[-1]),-1)
    if temporal is not None and len(features)>=3:
        # A persistent control should survive isolated digit or proposal errors.
        middle=features.median(0).values
        combined=torch.where(temporal[:,None],middle.repeat(1,2),combined)
    return combined,chosen[-1]


class RegionBinding(nn.Module):
    def __init__(self):
        super().__init__()
        self.prompt=nn.Sequential(nn.Linear(256,32),nn.GELU(),nn.Linear(32,16))
        self.fusion=nn.Sequential(nn.Linear(22,48),nn.GELU(),nn.Linear(48,1))

    def forward(self, visuals, characters):
        q=self.prompt(F.normalize(characters,dim=-1))
        return self.fusion(torch.cat([visuals,q],-1)).squeeze(-1)


@torch.no_grad()
def bind(router,detections,questions,base,temporal=False):
    codes,text,spans=binding_inputs(questions)
    if not codes:
        return base
    device=detections[0].device
    pool=None
    if temporal and len(detections[0])>=3:
        pool=torch.tensor([questions[i]["primitive"]=="noul" for i,a,b in spans for _ in range(b-a)],device=device)
    vis,rects=evidence(detections,torch.tensor(codes,device=device),pool)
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


def motion_code(q):
    if q["primitive"]!="choice" or q.get("descriptions") or len(q["options"])!=2:
        return None
    if set(q["options"]) not in ({"left","right"},{"up","down"}):
        return None
    if not re.search(r"\b(moving|moves|moved|motion|heading|traveling|travelling)\b",q["question"],re.I):
        return None
    return query_codes(dict(primitive="box",question=q["question"]))


def motion_answers(detections,questions,values):
    """Marginalize displacement over proposal pairs for literal numbered tracks."""
    obj,rects,_,chars=detections
    if len(obj)<2:
        return
    selected=[(j,motion_code(q)) for j,q in enumerate(questions) if motion_code(q)]
    if not selected:
        return
    indices=[j for j,_ in selected]
    digits=torch.tensor([v[0] for _,v in selected],device=obj.device)
    axis=torch.tensor([int("down" in questions[j]["options"]) for j in indices],device=obj.device)
    scores=region_matches(obj,chars,digits.expand(len(obj),-1,-1))
    centers=(rects[...,:2]+rects[...,2:])/2
    delta=centers[-1,None,:,:]-centers[0,:,None,:]
    direction=delta.permute(2,0,1)[axis].sign()
    weights=scores[0].softmax(-1).unsqueeze(2)*scores[-1].softmax(-1).unsqueeze(1)
    strength=(scores[0].amax(1)+scores[-1].amax(1)).clamp(max=0.).exp()
    p=(.5+.5*strength*(direction*weights).sum((1,2))).clamp(1e-6,1-1e-6)
    for j,z in zip(indices,torch.logit(p).tolist(),strict=True):
        values[j]=dict(logits=[z if label in ("right","down") else 0. for label in questions[j]["options"]],
                       readout="motion")
