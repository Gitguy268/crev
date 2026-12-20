import os
import subprocess
import sys
import time

start = time.monotonic()
try:
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        timeout=10, text=True).splitlines()
    if len(devices) != 2 or not all("T4" in name for name in devices):
        sys.exit(2)
    print("T4 pair", devices, time.monotonic() - start, flush=True)
except (OSError, subprocess.SubprocessError):
    sys.exit(2)

import importlib.metadata as meta
import json
import statistics
from pathlib import Path

import torch

if not torch.cuda.is_available() or torch.cuda.device_count() != 2 or any(
        torch.cuda.get_device_capability(i) != (7, 5) for i in range(2)):
    sys.exit(2)

versions = {p: meta.version(p) for p in
            ["torch", "transformers", "safetensors", "huggingface_hub", "tokenizers", "numpy"]}
print(versions, flush=True)
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
from transformers import SmolVLMModel

revision = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
model = SmolVLMModel.from_pretrained(
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct", revision=revision,
    torch_dtype=torch.float16, use_safetensors=True, trust_remote_code=False,
    attn_implementation="sdpa").eval().cuda()
params = sum(p.numel() for p in model.parameters())
assert 400_000_000 <= params <= 650_000_000
torch.manual_seed(7)
results = []
with torch.inference_mode():
    for images in (1, 2, 5):
        tokens = [model.config.image_token_id] * (64 * images) + [32] * 64
        ids = torch.tensor([tokens], device="cuda")
        pixels = torch.randn(1, images, 3, 512, 512, device="cuda", dtype=torch.float16)
        torch.cuda.reset_peak_memory_stats()
        samples = []
        for i in range(23):
            torch.cuda.synchronize()
            tic = time.perf_counter()
            hidden = model(input_ids=ids, pixel_values=pixels, use_cache=False).last_hidden_state
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - tic
            assert hidden.shape == (1, len(tokens), 960) and torch.isfinite(hidden).all()
            del hidden
            if i >= 3:
                samples.append(elapsed)
        results.append(dict(tiles=images, seconds=samples, samples_s=len(samples)/sum(samples),
                            p50_ms=statistics.median(samples)*1000,
                            peak_bytes=torch.cuda.max_memory_allocated()))
report = dict(revision=revision, devices=devices, versions=versions, parameters=params,
              results=results, script_seconds=time.monotonic()-start)
Path("spike.json").write_text(json.dumps(report, indent=2))
print(report, flush=True)
