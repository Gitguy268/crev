"""State and isolated query encoding for the pinned SmolVLM2 backbone."""
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

BASE = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
EDGES = ("left", "top", "right", "bottom")


def tiles(image):
    w, h = image.size
    yield "overview", (0, 0, w, h)
    if max(w, h) > 1024:
        for i in range(2):
            for j in range(2):
                yield f"row {i+1} col {j+1}", (j*w//2, i*h//2, (j+1)*w//2, (i+1)*h//2)


def queries(q, augment):
    kind, prompt = q["primitive"], q["question"]
    prefix = kind + "\n" + prompt
    if kind == "choice":
        options = q["options"]
        assert 1 <= len(options) <= 255 and len(set(options)) == len(options)
        labels = options
        if augment:
            assert sorted(q["permutation"]) == sorted(options)
            labels = options + q["permutation"]
        return [prefix + "\n" + label + "\n" + q.get("descriptions", {}).get(label, "") for label in labels]
    if kind == "score":
        levels = q["levels"]
        assert 2 <= len(levels) <= 255
        return [f"{prefix}\n{i+1}/{len(levels)} {level}" for i, level in enumerate(levels)]
    if kind == "noul" and "criteria" in q:
        prefix += "\ntrue " + q["criteria"]["true"] + "\nfalse " + q["criteria"]["false"]
    if kind not in ("noul", "box"):
        raise ValueError(kind)
    return [prefix]


@torch.no_grad()
def encode(model, tokenizer, state, images, questions, augment=False, overview=None):
    image_id = model.config.image_token_id

    def ids(text):
        tokens = tokenizer.encode(text, add_special_tokens=False).ids
        if image_id in tokens:
            raise ValueError("Reserved image marker in text")
        return tokens

    context = ids("State\n" + state)
    pixels = []
    overview_ids=[]
    for frame, image in enumerate(images):
        overview_ids.append(len(pixels))
        for label, rect in tiles(image):
            context.extend(ids(f"\nFrame {frame+1} {label}\n"))
            context.extend([image_id] * 64)
            tile = image.crop(rect).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
            pixels.append(torch.from_numpy(np.array(tile)).permute(2, 0, 1))
    rows = [context] + [ids(s) for q in questions for s in queries(q, augment)]
    if not questions or max(map(len, rows)) > model.config.text_config.max_position_embeddings:
        raise ValueError("Missing questions or context too long")
    lengths = torch.tensor(list(map(len, rows)), device=model.device)
    batch = nn.utils.rnn.pad_sequence([torch.tensor(r) for r in rows], batch_first=True).to(model.device)
    mask = torch.arange(batch.size(1), device=model.device)[None, :] < lengths[:, None]
    frames = None
    if pixels:
        frames = torch.stack(pixels).unsqueeze(0).to(model.device).float().div_(127.5).sub_(1)
        if overview is not None:
            overview.append(frames[0,overview_ids])
    hidden = model(input_ids=batch, attention_mask=mask.long(), pixel_values=frames,
                   use_cache=False).last_hidden_state
    last = hidden[torch.arange(1, len(rows), device=model.device), lengths[1:]-1]
    return hidden[0, :len(context)].clone(), last


class DecisionHead(nn.Module):
    def __init__(self, width=960):
        super().__init__()
        self.state = nn.Linear(width, 256, bias=False)
        self.query = nn.Linear(width, 256, bias=False)
        self.fusion = nn.Sequential(nn.Linear(256, 256), nn.GELU())
        self.out = nn.Linear(256, 1026)

    def forward(self, state, queries):
        s = self.state(F.layer_norm(state.float(), (state.shape[-1],)))
        q = self.query(F.layer_norm(queries.float(), (queries.shape[-1],)))
        attention = ((q @ s.T).float() / 16).softmax(-1)
        context = attention.to(s.dtype) @ s
        h = self.fusion(q + context + q * context)
        return self.out(h).float()


def boxes(edge_logits):
    grid = torch.linspace(0, 1, 256, device=edge_logits.device)
    v = (edge_logits.softmax(-1) * grid).sum(-1)
    a, b = v[..., :2], v[..., 2:]
    return torch.cat([torch.minimum(a, b), torch.maximum(a, b)], -1)
