"""Count the actual backbone on the meta device, without fetching weights."""
import json
import subprocess
import torch
import transformers
from storage import ROOT, preflight, save

counts = {}
for item in json.loads((ROOT / "licenses.json").read_text()):
    if item["role"] != "base":
        continue
    assert item["spdx"] == "Apache-2.0"
    url = item["url"].replace("/tree/", "/raw/") + "/config.json"
    preflight(1_000_000)
    config = transformers.AutoConfig.for_model(**json.loads(
        subprocess.check_output(["curl", "-fsSL", "--max-time", "30", url])))
    with torch.device("meta"):
        model = transformers.AutoModel.from_config(config, trust_remote_code=False)
    parts = {k: sum(p.numel() for p in module.parameters()) for k, module in model.named_children()}
    backbone = sum(p.numel() for p in model.parameters())
    assert sum(parts.values()) == backbone
    width = config.text_config.hidden_size
    # State and question projections, fusion, scalar, presence and four 256-bin edges.
    head = 2 * width * 256 + (256 + 1) * (256 + 2 + 4 * 256)
    counts[item["name"]] = dict(parts=parts, backbone=backbone, proposed_head=head,
                               projected_total=backbone + head)
for row, (lower, upper) in zip(counts.values(), [(400, 650), (850, 1250), (1800, 2350)], strict=True):
    assert lower * 1e6 <= row["projected_total"] <= upper * 1e6
save("docs/counts.json", (json.dumps(counts, indent=2) + "\n").encode())
