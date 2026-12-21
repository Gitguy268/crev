# Crev

Calibrated yes/no, multiple choice, score and box decisions over text, screenshots, documents and video frames in one forward pass.

[Model on Hugging Face](https://huggingface.co/Lucasgitguy-co/Crev-0.5B) · [V3 results](docs/V3_RESULTS.md) · [Architecture](docs/ARCHITECTURE_DECISION.md) · [Data](docs/DATA.md) · [Training](docs/TRAINING.md) · [Evaluation](docs/EVALUATION.md) · [License audit](LICENSE_AUDIT.md) · [Pinned inputs](licenses.json)

This repo holds the data, training and evaluation code. Crev 0.5B (v3) is on Hugging Face with its weights, a runtime and a model card. On the matched multiple choice panel it beat OpenJev 0.8B and 2B in all four domains. It narrowly misses my own release gate on calibration and on one streams question, and the card lists its limits. I developed it as Veldiq, so scripts, Kaggle jobs and file names still use that name.

## Earlier versions

[Corrected v2 results](docs/V2_RESULTS.md) show that the 647M model still fails Gate 2 on GUI, documents and calibration. The first 0.5B model [failed the held-out quality gate](docs/RESULTS.md). Moderation AUROC was 0.543 and its NLL rose from 0.325 to 4.058 after calibration. [Matched comparisons and the separate text study](docs/COMPARISON.md) show progress on intent classification. Native exports are pending. The 1B and 2B tiers have not started.

[Motion label correction](docs/MOTION.md) supersedes the original stream and pooled choice results. The first student trained with inverted motion targets and is quarantined. The two comparison models use frozen predictions. After correction, Veldiq and OpenJev 0.8B each scored 56.50% on stream choices.

## Archived 0.5B validation · v1

The original checkpoint combines a frozen SmolVLM2 backbone, a decision head, a numeric region reader and a small network associating queries with regions. There are 462,319,859 model parameters before post-hoc calibration. The validation run used 851 groups and 2,051 clean questions. These examples informed model selection.

| Domain | Noul accuracy | Choice accuracy | Score accuracy | Box presence accuracy | Mean IoU |
|---|---:|---:|---:|---:|---:|
| General | 100% | 44.3% | 100% | 100% | .997 |
| GUI | 100% | 57.2% | 100% | 100% | .995 |
| Documents | 100% | 65.1% | 100% | 100% | .992 |
| Streams | 100% | 51.2% | 100% | 100% | .997 |

The perfect columns reflect narrow procedural tasks. The score task counts two to five codes. Localization and presence use numeric controls in rendered layouts, with one present and one absent query per scene. The numbers do not establish performance on natural photographs or real interfaces. The binary documents column includes 34 generated policy questions. The independent moderation results are substantially worse.

[Per-source validation results](evals/combined_validation.json) show the remaining gaps. Choice accuracy was 24/220 on multilingual MASSIVE intents, 51/100 on iMet classes, 55/111 on simulated Roboarm movements and 34/60 on generated browser routes. Invoice classification (8/26) and grid direction (14/60) were below uniform chance. Do not rely on this checkpoint for live decisions.

## Reproduction checks

From the project root on SDrive with the audited packages available, run

```sh
python3 -B scripts/count_parameters.py
python3 -B scripts/probe_tokenizers.py
```

The sizing probe constructs backbone shapes on the PyTorch meta device. The tokenizer probe tests one question in eleven languages. The training and evaluation programs require private Kaggle datasets produced by the data preparation scripts. Model execution uses free Kaggle accelerators only. A successful encoder timing run does not measure end-to-end server latency.

Original code is MIT. Upstream models and data retain their own licenses.
