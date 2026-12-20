import json
from pathlib import Path
import torch

from train.regions import RegionReader
from train.region_fit import region_matches
from submit_student import bundle

cfg=json.loads(Path("configs/regions-05b.json").read_bytes())["config"]
script=bundle(cfg,cfg["stop_s"])
assert b"region_run(" in script and b"from train." not in script
with torch.device("meta"):
    net=RegionReader().eval()
    assert sum(p.numel() for p in net.parameters())==cfg["parameters"]
    output=net(torch.empty(3,3,512,512))
    assert [tuple(t.shape) for t in output]==[(3,12),(3,12,4),(3,12),(3,12,6,11)]
    assert region_matches(output[0],output[3],torch.zeros(3,7,6,dtype=torch.long)).shape==(3,7,12)
print("Region shapes and count verified on meta device")
