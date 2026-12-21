# License audit

Reviewed 2026-12-20. Scope covers direct inputs, including each whole VLM, and the indicated local tools. Approval is revision specific. Upstream pretraining corpora were not acquired or independently audited. Recheck new versions and Kaggle images before use. Preserve copyright, license and NOTICE files with derivatives. No upstream code is vendored.

* [HuggingFaceTB/SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/4cde9d208e19519c36917aa170fffc7e381aa0ad) 4cde9d208e19519c36917aa170fffc7e381aa0ad · base · Apache-2.0. Publisher card explicitly releases the complete SigLIP + SmolLM2 checkpoint under Apache 2.0.
* [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) 2fc06364715b967f1860aea9cf38778875588b17 · base · Apache-2.0. Publisher metadata and LICENSE, complete VLM including tokenizer.
* [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) 15852e8c16360a2fea060d615a32b45270f8a8fc · base · Apache-2.0. Publisher metadata and LICENSE, complete VLM including tokenizer.
* [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a · teacher · Apache-2.0. Publisher metadata and LICENSE. Local inference on free Kaggle accelerators only.
* [AlexWortega/openjev](https://huggingface.co/AlexWortega/openjev/tree/a20448012c213128955ca0c693e7c943865cab77) a20448012c213128955ca0c693e7c943865cab77 · eval · MIT. MIT publisher metadata. Pinned file tree contains qwen3.5-0.8b-nli-v2s-long and qwen3.5-2b-nli-v5. The 0.8B v5 card link has no corresponding weights here. Evaluation only. Retain Apache base notices. Exclude openjev/openjev.
* [datasets/anespo28/fincalc-nli](https://huggingface.co/datasets/anespo28/fincalc-nli/tree/498b53ab487ece83d38a2ab95ac601b959d319a0) 498b53ab487ece83d38a2ab95ac601b959d319a0 · train/eval · MIT. Tony Esposito, synthetic computed labels. V1 and v2 evaluated test only. V3 permits the official training file after normalized premise and pair deduplication against all holdouts. Report as supervised. Prior OpenJev evaluation disclosed.
* [datasets/AmazonScience/massive](https://huggingface.co/datasets/AmazonScience/massive/tree/ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740) ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740 · train/eval · CC-BY-4.0. MASSIVE, copyright Amazon.com Inc. or its affiliates. Raw data only. Convert utterances to intent decisions, preserve official splits and source IDs, credit and link under CC BY 4.0.
* [datasets/timm/imet-open-access](https://huggingface.co/datasets/timm/imet-open-access/tree/9e3ebbf5c1165343e0521641ad950b06aca839f5) 9e3ebbf5c1165343e0521641ad950b06aca839f5 · train/eval · CC0-1.0. Card covers both derived labels and original Met Open Access images. Public domain dedication permits commercial reuse. Keep object URLs.
* [qvac/VisionPsy-Nano-460M](https://huggingface.co/qvac/VisionPsy-Nano-460M/tree/a779cb695f7627c36ded60a82a8c3cc73f03fa24) a779cb695f7627c36ded60a82a8c3cc73f03fa24 · comparison · Apache-2.0. Card and LICENSE. Configuration only, no remote code.
* [python](https://github.com/python/cpython) 3.15.3 · runtime · PSF-2.0. Installed metadata or upstream license. External dependency only. Commercial use permitted with notices retained. No binaries vendored.
* [torch](https://github.com/pytorch/pytorch) 2.15.0 · runtime · BSD-3-Clause. Installed metadata or upstream license. External dependency only. Commercial use permitted with notices retained. No binaries vendored.
* [tokenizers](https://github.com/huggingface/tokenizers) 0.23.3 · runtime · Apache-2.0. Installed metadata or upstream license. External dependency only. Commercial use permitted with notices retained. No binaries vendored.
* [transformers](https://github.com/huggingface/transformers) 5.27.0 · runtime · Apache-2.0. Installed metadata or upstream license. External dependency only. Commercial use permitted with notices retained. No binaries vendored.
* [safetensors](https://github.com/safetensors/safetensors) 0.8.0 · runtime · Apache-2.0. Installed metadata or upstream license. External dependency only. Commercial use permitted with notices retained. No binaries vendored.
* [huggingface_hub](https://github.com/huggingface/huggingface_hub) 2.7.0 · runtime · Apache-2.0. Installed metadata or upstream license. External dependency only. Commercial use permitted with notices retained. No binaries vendored.
* [numpy](https://github.com/numpy/numpy) 2.5.5 · runtime · BSD-3-Clause. Installed metadata or upstream license. External dependency only. Commercial use permitted with notices retained. No binaries vendored.
* [Pillow](https://github.com/python-pillow/Pillow) 13.0.0 · runtime · MIT-CMU. Installed metadata or upstream license. External dependency only. Commercial use permitted with notices retained. No binaries vendored.
* [pyarrow](https://github.com/apache/arrow) 26.0.1 · runtime · Apache-2.0. Installed metadata or upstream license. External dependency only. Commercial use permitted with notices retained. No binaries vendored.
* [MASSIVE 1.0](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz) 1.0 · train/eval · CC-BY-4.0. Original Amazon archive. Publisher NOTICE github.com/alexa/massive at f966f21846043aabef9b0f974fa7970027f43738. Text only, no SLURP audio.
* [SLURP text](https://github.com/pswietojanski/slurp/blob/8eb16545762be97ace75334109d73824217311f1/LICENSE.txt) 8eb16545762be97ace75334109d73824217311f1 · upstream raw text · CC-BY-4.0. Bastianelli et al., SLURP (2020). Text rights checked separately, localized by Amazon. Never use the audio.
* [Roboto Regular](https://raw.githubusercontent.com/googlefonts/roboto-2/38062f4b4a0be4346d07a928408da21602545e9e/src/hinted/Roboto-Regular.ttf) 38062f4b4a0be4346d07a928408da21602545e9e · runtime · Apache-2.0. Google Fonts repository LICENSE. Latin text and digits in generated screenshots. No font files redistributed.
* [Veldiq fixtures](https://github.com/Gitguy268/veldiq) scenes-v1, routes-v1, challenge-1, regions-v1 · train/eval · MIT. Original procedural scenes and authored questions. Keep generator versions and split seeds separate from external benchmarks.
* [OpenAI moderation test](https://raw.githubusercontent.com/openai/moderation-api-release/f4ab51b5edd3bfbcb349a56324274235b674e0e4/data/samples-1680.jsonl.gz) f4ab51b5edd3bfbcb349a56324274235b674e0e4 · eval · MIT. Copyright 2022 OpenAI. GitHub LICENSE and README checked. Held-out only. No API requests. Do not infer missing labels.
* [datasets/RedCatTeam/Roboarm-v1](https://huggingface.co/datasets/RedCatTeam/Roboarm-v1/tree/5a0086e6c7fac99b03fb48adf5850c7e6b0fda05) 5a0086e6c7fac99b03fb48adf5850c7e6b0fda05 · train/eval · Apache-2.0. Publisher license section and metadata agree. Simulated custom arm, procedural rooms, embedded camera PNGs. Split by episode.

MASSIVE attribution applies to raw data only under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Do not relicense examples. Credit The Metropolitan Museum of Art, Open Access for iMet. No dataset redistribution planned. MIT-CMU, PSF and BSD allow commercial use with notice retention. PyTorch and NumPy distributions include additional permissive components. Use external installations and preserve their bundled terms. Export runtimes require separate review before acquisition.

## Kaggle probes

Preinstalled packages reported by the two T4 jobs. Versions checked against PyPI metadata after the jobs finished. No runtime files redistributed. The CUDA build suffix is recorded for PyTorch. Python and Pillow patch versions were missing from the first reports. Require them in future runs.

* [torch](https://pypi.org/project/torch/2.11.0/) 2.11.0+cu130 · runtime · BSD-3-Clause
* [transformers](https://pypi.org/project/transformers/5.20.2/) 5.20.2 · runtime · Apache-2.0
* [safetensors](https://pypi.org/project/safetensors/0.8.0/) 0.8.0 · runtime · Apache-2.0
* [huggingface_hub](https://pypi.org/project/huggingface_hub/1.33.0/) 1.33.0 · runtime · Apache-2.0
* [tokenizers](https://pypi.org/project/tokenizers/0.23.3/) 0.23.3 · runtime · Apache-2.0
* [numpy](https://pypi.org/project/numpy/2.1.3/) 2.1.3 · runtime · BSD-3-Clause

* [Python 3.13.16](https://github.com/python/cpython/blob/v3.13.16/LICENSE) · runtime · PSF-2.0. Kaggle preinstalled interpreter. PSF section 2 grants royalty-free commercial use with notice retention. No redistribution. Challenge also confirmed Pillow 13.0.0 as audited above.

* [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) · base · MIT. The author marks the complete multilingual E5 small encoder MIT. Use only its safetensors, configuration and tokenizer with remote code disabled.

* [datasets/google/civil_comments](https://huggingface.co/datasets/google/civil_comments/tree/f2970eb3a55777454c94069077cc8d9b5866312d) · train/eval · CC0-1.0. Google publishes Civil Comments as CC0. Public domain dedication permits commercial adaptation. Only raw comments and annotation fractions for supervised training and independent evaluation. Keep texts private.

* [kweinmeister/distilbert-mnli](https://huggingface.co/kweinmeister/distilbert-mnli/tree/4a3a22a828d926b70e82c71519bebc3179327ca0) · base · Apache-2.0. Publisher card explicitly grants Apache 2.0 for the MNLI checkpoint. Only use tokenizer, config and safetensors. No upstream training dataset, predictions, pickled arguments or custom code. Prior training overlap remains unknown.

## Exclusions

* [AI2 GUI data](https://huggingface.co/datasets/allenai/MolmoPoint-GUISyn/tree/24bb3e990bb1e48796d80ade9dbc858dda695e75) has conflicting Apache metadata and ODC-BY terms in the card, plus third party terms.
* [Decision Index](https://huggingface.co/spaces/multimodalart/jev-decision-index/tree/bc93d1d519daa7151ea620382197a748a0c63481) lacks a blanket license for benchmark redistribution. Review individual task sources. No leaderboard assets copied.
* No LFM weights, CC BY-NC OpenJev fork, unlicensed scripts or benchmark test rows in training.
* [Aegis 2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0/tree/d86bb8bedff51d25ac834ab7838f1cc61acb7a2c) includes mixed upstream material and synthetic outputs from teachers outside this project's allowlist. Excluded from ingestion.
