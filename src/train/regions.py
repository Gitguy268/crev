"""Parallel proposal, character and highlight heads for numeric controls."""
import torch
from torch import nn
from torch.nn import functional as F


def conv(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.BatchNorm2d(b),nn.SiLU())


def region_iou(a,b):
    def area(x):
        return x.clamp_min(0).prod(-1)
    overlap = area(torch.minimum(a[...,2:],b[...,2:])-torch.maximum(a[...,:2],b[...,:2]))
    union = area(a[...,2:]-a[...,:2])+area(b[...,2:]-b[...,:2])-overlap
    return overlap/union.clamp_min(1e-8)


class RegionReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.detector = nn.Sequential(conv(3,16,2),conv(16,24,2),conv(24,32,2),
            conv(32,48),conv(48,64),conv(64,64),conv(64,64),nn.Conv2d(64,5,1))
        self.reader = nn.Sequential(conv(3,24),conv(24,32,2),conv(32,48),conv(48,64,2),
            conv(64,96),conv(96,96,2),nn.Flatten(),nn.Linear(96*4*10,256),nn.SiLU(),nn.Linear(256,67))
        y,x = torch.meshgrid(torch.arange(32),torch.arange(32),indexing="ij")
        self.register_buffer("centers",(torch.stack([x,y],-1).view(1,-1,2)+.5)/32)
        y,x = torch.meshgrid(torch.linspace(-1,1,32),torch.linspace(-1,1,80),indexing="ij")
        self.register_buffer("samples",torch.stack([x,y],-1))

    def locate(self, images):
        raw = self.detector(F.avg_pool2d(images,2)).float().flatten(2).transpose(1,2)
        center = self.centers + .03*raw[...,1:3]
        half = .06*F.softplus(raw[...,3:5])
        return raw[...,0],torch.cat([center-half,center+half],-1).clamp(0,1)

    def read(self, images, rects):
        n,k,_ = rects.shape
        a,b = rects[...,:2],rects[...,2:]
        grid = (a+b-1)[:,:,None,None] + self.samples*(b-a)[:,:,None,None]
        patches = F.grid_sample(images,grid.reshape(n,k*32,80,2),align_corners=False)
        patches = patches.reshape(n,3,k,32,80).transpose(1,2).reshape(n*k,3,32,80)
        result = self.reader(patches).float().reshape(n,k,67)
        return result[...,0],result[...,1:].reshape(n,k,6,11)

    def forward(self, images):
        scores,rects = self.locate(images)
        peaks = F.max_pool2d(scores.reshape(-1,1,32,32),3,1,1).flatten(1)
        logits,ids = scores.masked_fill(scores<peaks,-100.).topk(12,1)
        regions = rects.gather(1,ids[...,None].expand(-1,-1,4))
        highlight,characters = self.read(images,regions)
        return logits,regions,highlight,characters


def region_loss(model, images, labels):
    scores,boxes = model.locate(images)
    target = labels[...,:4]
    valid = labels[...,4]>=0
    xy = ((target[...,:2]+target[...,2:])*16).long().clamp(0,31)
    idx = xy[...,0]+32*xy[...,1]
    truth = torch.zeros_like(scores).scatter_add_(1,idx,valid.float()).clamp_max(1)
    focal = (scores.sigmoid()-truth).square()*F.binary_cross_entropy_with_logits(scores,truth,reduction="none")
    obj = focal.sum()/valid.sum()
    pred = boxes.gather(1,idx[...,None].expand(-1,-1,4))
    geometry = (1-region_iou(pred,target)+8*(target-pred).abs().mean(-1))[valid].mean()
    jitter = (torch.rand_like(target)-.5)*.12*(target[...,2:]-target[...,:2]).repeat(1,1,2)
    crops = torch.where(valid[...,None],target+jitter,target[:,:1])
    highlight,chars = model.read(images,crops)
    active = F.binary_cross_entropy_with_logits(highlight[valid],labels[...,4][valid])
    ce = F.cross_entropy(chars[valid].flatten(0,1),labels[...,5:][valid].long().flatten())
    return obj + 3*geometry + active + 3*ce
