"""Losses over a single shared-state group."""
import torch
from torch.nn import functional as F
from train.model import EDGES, boxes


def giou(a, b):
    def area(x):
        return x.clamp_min(0).prod(-1)
    overlap = area(torch.minimum(a[2:], b[2:]) - torch.maximum(a[:2], b[:2]))
    union = area(a[2:]-a[:2]) + area(b[2:]-b[:2]) - overlap
    cover = area(torch.maximum(a[2:], b[2:]) - torch.minimum(a[:2], b[:2]))
    return overlap / union.clamp_min(1e-8) - (cover-union) / cover.clamp_min(1e-8)


def loss(outputs, questions, sanity=False):
    pos, terms = 0, []
    for q in questions:
        kind, y = q["primitive"], q["target"]
        row = outputs[pos]
        pos += 1
        if kind == "box":
            term = F.binary_cross_entropy_with_logits(row[1], row.new_tensor(float(y is not None)))
            if y is not None:
                edge = row[2:].view(4, 256)
                target = row.new_tensor([y[k] for k in EDGES])
                pred = boxes(edge)
                term = term + F.cross_entropy(edge, (target*255).round().long())
                term = term + 4*F.l1_loss(pred, target) + 1-giou(pred, target)
        else:
            if kind == "noul":
                logits = torch.stack([row.new_zeros(()), row[0]])
                target = row.new_tensor([1-float(y), float(y)])
            else:
                options = q["options" if kind == "choice" else "levels"]
                n = len(options)
                logits = outputs[pos-1:pos-1+n, 0]
                pos += n-1
                target = row.new_zeros(n)
                target[options.index(y)] = 1
            logp = logits.log_softmax(0)
            p = logp.exp()
            smooth = 0 if sanity or kind == "noul" else 0.01
            term = -((target*(1-smooth) + smooth/len(target))*logp).sum()
            if kind == "noul":
                term = term + (p[1]-target[1]).square()
            elif kind == "score":
                term = term + (p-target).cumsum(0).square().mean()
            elif kind == "choice":
                aligned = [q["permutation"].index(x) for x in options]
                other = outputs[pos:pos+n, 0][aligned].log_softmax(0)
                pos += n
                term = term + 0.25*F.kl_div(other, p.detach(), reduction="sum")
            if "teacher" in q and not sanity:
                term = term + 0.25*F.kl_div(logp, row.new_tensor(q["teacher"]), reduction="sum")
        terms.append(term if sanity else term*q["weight"])
    assert pos == len(outputs)
    # A constant divisor preserves cell mass across groups of different sizes.
    return torch.stack(terms).sum() / (len(terms) if sanity else 24960/8160)
