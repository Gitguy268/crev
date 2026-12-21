"""Features for financial entailment and a four-action highlighted row classifier."""
import math
import re
import torch
from torch import nn
from torch.nn import functional as F

ACTIONS=("Export","Upload","Review","Share")
FIN_ORDER=("contradiction","entailment","neutral")
MEASURES=("ebitda","revenue","gross debt","cash balance","net interest expense","facility amount",
          "all-in interest rate","latest property valuation","outstanding loan balance","net operating income",
          "annual debt service","non-performing loans","gross loans","cet1 capital","risk-weighted assets",
          "loan loss provisions")
FORMULAS=(
    (r"leverage|net debt to ebitda",(2,3,0)),
    (r"net debt",(2,3)),
    (r"ebitda margin",(0,1)),
    (r"interest cover|\bicr\b",(0,4)),
    (r"annual interest|yearly interest",(5,6)),
    (r"loan-to-value|\bltv\b",(8,7)),
    (r"debt service cover|\bdscr\b",(9,10)),
    (r"npl ratio|non-performing loans? ratio",(11,12)),
    (r"cet1 (?:capital )?ratio|common equity tier 1 ratio",(13,14)))
AMOUNT=re.compile(r"([$£€])\s*(-?\d[\d,]*(?:\.\d+)?)\s*(million|billion|bn|m)?|(-?\d+(?:\.\d+)?)\s*(%|times\b|x\b)",re.I)


def quantity(match):
    _,money,unit,number,scale=match.groups()
    raw=(money or number).replace(",","")
    multiplier={"million":1e6,"billion":1e9,"m":1e6,"bn":1e9}.get((unit or "").lower(),1.)
    value=float(raw)*multiplier
    if not math.isfinite(value) or abs(value)>1e20:
        raise ValueError("Amount exceeds supported range")
    return value,multiplier*10**(-len(raw.partition(".")[2])),scale


def financial_state(text):
    facts=[]
    for line in re.split(r"\n|(?<=\.)\s+",text.casefold()):
        if "prior year" in line:
            continue
        amount=AMOUNT.search(line)
        if not amount:
            continue
        for i,name in enumerate(MEASURES):
            if name in line:
                before,after=line[:amount.start()].split(name,1) if name in line[:amount.start()] else ("","")
                subject=re.sub(r"^(the |of )| (reported|was)$","",(before or after).strip(" -:|()"))
                if not subject or subject=="the":
                    subject=re.sub(r"^of | was$","",after.strip(" -:|()"))
                if subject:
                    facts.append((subject,i,*quantity(amount)[:2]))
                break
    return facts


def financial_input(facts,claim):
    claim=claim.casefold()
    numbers=[quantity(m) for m in AMOUNT.finditer(claim)]
    if not numbers:
        return None
    for op,(pattern,required) in enumerate(FORMULAS):
        if re.search(pattern,claim):
            break
    else:
        op=len(FORMULAS)
        required=tuple(i for i,name in enumerate(MEASURES) if name in claim)
        if len(required)!=1:
            return None
    values={i:(v,precision) for entity,i,v,precision in facts if entity in claim}
    actual,unit,kind=numbers[0]
    features=[float(i==op) for i in range(len(FORMULAS)+1)]
    features.extend(float(i in values) for i in required)
    features.extend([0.]*(3-len(required)))
    features+=[float(bool(values)),float(set(required)<=values.keys()),float(kind=="%"),float(kind is None),
               float(len(numbers)>1),float("breach" in claim),float("meet" in claim),
               float(numbers[-1][0]>actual),float(numbers[-1][0]<actual)]
    def compute(args):
        a,b,c=(args+[1.,1.])[:3]
        if len(args)==1:
            return a
        if op==0:
            return (a-b)/(c or 1.)
        if op==1:
            return a-b
        if op==4:
            return a*b/100
        return a/(b or 1.)*(100 if op in (2,5,7,8) else 1)
    args=[values.get(i,(0.,0.))[0] for i in required]
    expected=compute(args)
    uncertainty=0.
    for j,i in enumerate(required):
        changed=args.copy()
        changed[j]+=values.get(i,(0.,0.))[1]/2
        uncertainty+=abs(compute(changed)-expected)
    error=abs(expected-actual)
    rel=error/max(1e-8,abs(actual),abs(expected))
    features.extend(math.tanh(rel*k) for k in (1,10,100,1000,10000))
    features.extend([math.tanh(error/unit),math.tanh(error/(unit/2+uncertainty)),
                     float(error<=unit*.500001),float(error<=unit/2+uncertainty+1e-8),
                     float(expected>actual)])
    assert len(features)==32 and all(map(math.isfinite,features))
    return features


def row_order(q):
    if (q["primitive"]=="choice" and not q.get("descriptions") and set(q["options"])==set(ACTIONS)
            and re.search(r"\b(blue|highlighted|selected)\b",q["question"],re.I)):
        return [ACTIONS.index(s) for s in q["options"]]


class FieldHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.finance=nn.Sequential(nn.Linear(32,96),nn.GELU(),nn.Linear(96,64),nn.GELU(),nn.Linear(64,3))
        self.action=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.GELU(),nn.MaxPool2d(2),
                                  nn.Conv2d(16,32,3,padding=1),nn.GELU(),nn.MaxPool2d(2),
                                  nn.Conv2d(32,48,3,padding=1),nn.GELU(),nn.MaxPool2d(2),
                                  nn.Flatten(),nn.Linear(48*6*24,64),nn.GELU(),nn.Linear(64,4))

    def strips(self,images,y):
        # shortcut: left-aligned text in a desktop list, expand with real UI supervision.
        pixels=images[:,:, :,128:320].mean(1,keepdim=True)
        rows=(y*512).round().long()[:,None]+torch.arange(-24,24,device=y.device)
        return pixels.gather(2,rows.clamp(0,511)[:,None,:,None].expand(-1,1,-1,192))

    def answer(self,images,detections,questions,results):
        indices=[(i,row_order(q)) for i,q in enumerate(questions) if row_order(q)]
        if not indices:
            return
        obj,rects,highlight,_=detections
        pick=(F.logsigmoid(obj[-1])+F.logsigmoid(highlight[-1])).argmax()
        y=rects[-1,pick,1::2].mean().view(1)
        scores=self.action(self.strips(images[-1:],y))[0]
        for j,order in indices:
            results[j]=dict(logits=scores[order].tolist(),readout="action")
