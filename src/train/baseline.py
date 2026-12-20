"""Direct three-way FinCalc and independent entailment readouts from the audited OpenJev checkpoints."""
from collections import defaultdict
import io
import random

from PIL import Image
import torch
from transformers import AutoModelForSequenceClassification, AutoProcessor

from train.predict import metadata, variants

OPENJEV = "AlexWortega/openjev"
OPENJEV_REV = "a20448012c213128955ca0c693e7c943865cab77"
FOLDERS = {"0.8B":"qwen3.5-0.8b-nli-v2s-long", "2B":"qwen3.5-2b-nli-v5"}
PROCESSORS = {"0.8B":"2fc06364715b967f1860aea9cf38778875588b17",
              "2B":"15852e8c16360a2fea060d615a32b45270f8a8fc"}


def comparison_panel(rows):
    """Fixed case selection, never stratified on student or baseline predictions."""
    groups = defaultdict(list)
    for r in rows:
        assert r["split"] == "test"
        groups[r["source"],r["lang"]].append(r)
    panel = []
    for key, group in sorted(groups.items()):
        n = {"massive":20,"imet":100}.get(key[0],len(group))
        panel.extend(random.Random("comparison-v1/"+"/".join(key)).sample(group,n))
    return sorted(panel,key=lambda r:r["case_id"])


def hypotheses(row, question):
    if row["source"] == "fincalc":
        assert question["options"] == ["contradiction","entailment","neutral"]
        return [question["question"]]
    options = question.get("options", question.get("levels", ["no","yes"]))
    return [f'The answer to "{question["question"]}" is {opt}: {opt}' for opt in options]


class Baseline:
    def __init__(self, tier):
        self.model = AutoModelForSequenceClassification.from_pretrained(
            OPENJEV, revision=OPENJEV_REV, subfolder=FOLDERS[tier],
            dtype=torch.float16, use_safetensors=True, trust_remote_code=False,
            attn_implementation="sdpa").eval().cuda()
        config = self.model.config
        assert config.id2label == {0:"contradiction",1:"entailment",2:"neutral"}
        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-"+tier,
            revision=PROCESSORS[tier],trust_remote_code=False)
        self.processor.tokenizer.padding_side = "right"
        assert self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>") == config.image_token_id
        self.template = config.nli_template

    @torch.inference_mode()
    def logits(self, state, images, hypotheses):
        premise = "<|vision_start|><|image_pad|><|vision_end|>"*len(images) + state.strip()
        texts = [self.template.format(premise=premise,hypothesis=h.strip()) for h in hypotheses]
        cap = 4 if images else 16
        parts = []
        for i in range(0,len(texts),cap):
            chunk = texts[i:i+cap]
            batch = self.processor(text=chunk,images=images*len(chunk) if images else None,
                                   padding=True,return_tensors="pt").to("cuda")
            assert batch.input_ids.shape[1] <= 4096
            last = batch.attention_mask.sum(1)-1
            latent = self.model.base_model(**batch,use_cache=False).last_hidden_state
            values = self.model.score(latent[torch.arange(len(chunk),device=latent.device),last])
            assert values.shape == (len(chunk),3) and torch.isfinite(values).all()
            parts.append(values.float().cpu())
        return torch.cat(parts)

    def predict(self, row, media):
        for variant,state,keys,questions in variants(row):
            images = [Image.open(io.BytesIO(media[k])).convert("RGB") for k in keys]
            for image in images:
                image.thumbnail((1024,1024))
            for j,q in enumerate(questions):
                if q["primitive"] == "box":
                    continue
                if variant in ("reverse","shuffle1","shuffle2"):
                    if q["primitive"] != "choice" or row["source"] == "fincalc":
                        continue
                scores = self.logits(state,images,hypotheses(row,q))
                logits = scores[0] if row["source"] == "fincalc" else scores.log_softmax(1)[:,1]
                yield dict(**metadata(row,j,q,variant),logits=logits.tolist())
