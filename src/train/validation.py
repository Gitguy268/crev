"""Evaluate the frozen features with the EMA head without fitting on validation."""
from collections import defaultdict
import math
import torch
from train.model import EDGES, boxes


def predictions(out, questions):
    pos = 0
    for q in questions:
        kind = q["primitive"]
        n = len(q.get("options", q.get("levels", [0])))
        block = out[pos:pos+n]
        pos += n
        if kind == "box":
            coords = boxes(block[0, 2:].view(4,256))
            yield dict(logits=[0.,block[0,1].item()], box=dict(zip(EDGES,coords.tolist())))
        elif kind == "noul":
            yield dict(logits=[0.,block[0,0].item()])
        else:
            yield dict(logits=block[:,0].tolist())
    assert pos == len(out)


def overlap(a,b):
    def area(rect):
        return max(0.,rect["right"]-rect["left"])*max(0.,rect["bottom"]-rect["top"])
    inter = area({k:(max if k in ("left","top") else min)(a[k],b[k]) for k in EDGES})
    return inter / max(1e-12, area(a)+area(b)-inter)


@torch.no_grad()
def validate(head, rows, features):
    scores = defaultdict(list)
    for i, row in enumerate(rows):
        out = head(*features(i)).cpu()
        for q,pred in zip(row["questions"],predictions(out,row["questions"]),strict=True):
            kind, target = q["primitive"], q["target"]
            d = row["domain"]
            if kind == "box":
                if target is not None:
                    scores[d,"iou"].append(overlap(pred["box"],target))
                target = target is not None
            labels = q.get("options", q.get("levels", [False,True]))
            logits = pred["logits"]
            assert len(labels) == len(logits) and all(map(math.isfinite,logits))
            pick = min(range(len(labels)), key=lambda j: (-logits[j],str(labels[j])))
            scores[d,kind].append(float(labels[pick] == target))
    result = {"/".join(key):sum(v)/len(v) for key,v in scores.items()}
    assert len(result) == 20
    return dict(mean=sum(result.values())/len(result), cells=result)
