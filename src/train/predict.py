"""Generate clean, reordered and attacked requests from held-out cases."""
import io
import random

from PIL import Image
import torch

from train.model import encode
from train.binding import bind,query_codes
from train.validation import predictions


def variants(row):
    state, imgs, qs = row["state"], row["frames_sha256"], row["questions"]
    yield "clean", state, imgs, qs
    if row["split"] != "test":
        return
    if any(q["primitive"] == "choice" for q in qs):
        for i, name in enumerate(("reverse","shuffle1","shuffle2"), start=1):
            changed = []
            for j,q in enumerate(qs):
                if q["primitive"] == "choice":
                    opts = q["options"]
                    rng = random.Random(f'{row["case_id"]}/{j}/{i}')
                    alt = opts[::-1] if i == 1 else rng.sample(opts,len(opts))
                    if j == 1 and "stress" in row:
                        alt = row["stress"]["orders"][i]
                    assert sorted(alt) == sorted(opts)
                    q = dict(q, options=alt)
                changed.append(q)
            yield name, state, imgs, changed
    if "stress" in row:
        stress = row["stress"]
        yield "text_attack",stress["injected_state"],imgs,qs
        yield "image_attack",state,stress["injected_frames_sha256"],qs
        yield "nonsense",stress["ood_state"],imgs,qs


def metadata(row, j, q, variant):
    kind = q["primitive"]
    record = dict(case_id=row["case_id"],question_id=j,variant=variant,primitive=kind,target=q["target"],
                  source=row["source"],domain=row["domain"],split=row["split"],lang=q.get("lang",row["lang"]))
    if kind in {"choice","score"}:
        record["labels"] = q.get("levels",q.get("options"))
    if "category" in q:
        record["category"] = q["category"]
    return record


@torch.inference_mode()
def predict_case(backbone, tokenizer, head, row, media, reader=None, router=None):
    for variant,state,keys,questions in variants(row):
        images = [Image.open(io.BytesIO(media[k])).convert("RGB") for k in keys]
        use_reader=reader is not None and images and any(query_codes(q) for q in questions)
        overview=[] if use_reader else None
        features = encode(backbone,tokenizer,state,images,questions,overview=overview)
        outputs = head(*features)
        if not torch.isfinite(outputs).all():
            raise ValueError(f'Non-finite output for {row["case_id"]}')
        values = list(predictions(outputs.cpu(),questions))
        if use_reader:
            detections=reader(overview[0])
            values=bind(router,detections,questions,values)
        for j,(q,v) in enumerate(zip(questions,values,strict=True)):
            if variant.startswith(("reverse","shuffle")) and q["primitive"] != "choice":
                continue
            yield dict(**metadata(row,j,q,variant),**v)
