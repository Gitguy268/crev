# Veldiq architecture decision

2026-12-20 · initial design for controlled experiments

Start with SmolVLM2 for 0.5B. Use Qwen3.5 for 1B and 2B only after 0.5B clears validation, native parity and private staging. Preserve the pretrained alignment between vision and text. Remove the vocabulary output and any multi-token prediction modules. Base model licensing covers the checkpoints. No claims about unknown overlap in upstream pretraining.

## Sizing and feasibility

[Parameter accounting](counts.json) uses Transformers 5.27.0 AutoModel on the meta device with pinned config files. Stored elements include tensors that may be tied or unused in a decision backbone. The final column is a planning estimate (2 bytes per backbone and proposed head parameter, excluding activations, optimizer, workspace, cache and fragmentation).

| Tier | Stored elements | Backbone | Proposed total | FP16 GiB per replica |
|---|---:|---:|---:|---:|
| 0.5B | 507,482,304 | 460,173,504 | 460,994,498 | 0.86 |
| 1B | 873,438,784 | 852,985,920 | 853,839,682 | 1.59 |
| 2B | 2,274,069,824 | 2,213,241,664 | 2,214,619,714 | 4.12 |

Recount the actual trained graph, including calibration and any unmerged adapters. The 1B tier has little room for pruning. The small tier needs no exception. Keep optimizer and FP32 master weights on trainable parts only. With 16 bytes per parameter a full 2B update alone exceeds 32 GiB. Start with frozen encoders and train fusion, then adapt upper layers if needed. Each T4 must hold its own replica. Use FP16 scaling on T4 and BF16 on TPU.

| Candidate and primary evidence | Input and export trade-off | Outcome |
|---|---|---|
| [SmolVLM2 500M](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) | English-oriented, video pretrained, 512 px tiles with 16 px patches, 4x4 pixel shuffle, 64 tokens per tile. Native Transformers and upstream split ONNX examples. | First choice. CJK token cost is a risk. |
| [VisionPsy Nano](https://huggingface.co/qvac/VisionPsy-Nano-460M) | Apache, 507,363,296 stored, 512 px tiles, 64 tokens per tile, up to 2048 px. Strong publisher still-image results. SmolLM2 tokenizer, custom class, video transfer uncertain. | Reserve for an ablation if alignment is weak. No remote code execution. |
| [SmolVLM2 2.2B](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct) | Apache, 2,246,784,880 stored. Video and conventional attention help deployment. English-oriented. | Lower multilingual priority. |
| [InternVL3.5 1B](https://huggingface.co/OpenGVLab/InternVL3_5-1B) | Apache card, 1,060,897,792 stored. Dynamic crops with custom loading path. | Viable fallback if Qwen recurrent operations block export. |
| [PaddleOCR VL 1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) | Apache, 958,588,736 stored. Variable resolution, OCR specialization. | Less evidence for action selection and video. |
| [Qwen3.5 small](https://huggingface.co/Qwen/Qwen3.5-0.8B) and [2B](https://huggingface.co/Qwen/Qwen3.5-2B) | Apache, multilingual, variable grids with 16 px patches and spatial merge 2. Gated DeltaNet recurrence needs explicit export testing. | Prefer language efficiency at larger sizes. |
| [Qwen3 VL 2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | Apache, 2,127,532,032 stored, conventional attention and variable grids. | 2B fallback. |
| [Qwen2.5 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) with [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-224) vision only | Apache components. 494M plus roughly 86M vision and projector could fit. Using the full dual encoder adds 375M and exceeds the limit. | New cross-modal alignment would consume scarce quota. |

[Tokenizer probe](tokenizers.json) counts tokens on one translated question. All eleven strings round-tripped. SmolVLM2 needed 19/28/32 tokens for Chinese/Japanese/Korean, Qwen needed 6/8/8. Both needed 8 for English. This tests encoding only. Measure each language and report truncation before comparing quality.

## Single-pass interface

Build one padded batch with one shared media/state row and isolated rows for questions or question-candidate pairs. Use the same frozen backbone once, applying the vision tower only to real tiles. Mask padding throughout. Keep a global view plus spatially indexed crops for documents and UI. Record inverse resize, padding, image and frame transforms. Compare multiple images in the state row, preserving image boundaries and temporal order. Never feed untrusted state into a candidate description.

Project contextual state tokens and final question states separately to 256 channels without bias. Apply scaled dot-product cross-attention to shared state and add the query residual. Feed through a 256-wide affine layer with GELU. Predicted head sizes include two scalar outputs and 4 × 256 spatial logits, all biased. Use the same learned maps across every question. Reusing shared states avoids duplicating vision 255 times. Test padding, permutation and mixed fan-out against isolated execution.

* Noul uses a sigmoid and optional true/false criteria. Return only p.
* Choice uses a shared scalar per independently encoded option, masking invalid slots before softmax. No global option index. Break ties by canonical label. Train with permutation consistency KL. A singleton has mass one.
* Score adds ordinal rank to each level text and returns the expectation on the supplied scale with the level distribution and legend. Calibrate correctness separately for choice and score.
* Box uses four parallel edge distributions and a presence scalar per target. Take expected normalized bin centers, order opposing edges, then map to the original image. Train with bin CE, L1 and generalized IoU on present objects only. Use separate queries for multiple targets.

Next-token readout is convenient for fixed verbalizers but ties decisions to tokenizer details and cannot ground boxes alone. A fully new multimodal encoder also sacrifices existing alignment. The selected graph contains no sampling, decoding loop or generated coordinates.

## Portability and measurement

Prefer one native graph where supported. Otherwise export the state and independent query rows as one backbone batch and run the head directly over hidden states in the same forward computation. GGUF requires hidden-state access and a vision projector, plus an explicitly versioned head. No completion endpoint. For ONNX, WebGPU, OpenVINO, TensorRT, Core ML, LiteRT and ExecuTorch test masked attention, dynamic shapes, grid transforms and recurrent operators before choosing fused or split graphs. MLX must implement the identical mask and reductions. Measure end to end including preprocessing, transfers, calibration and inverse coordinates. Reject unreported fallback.

T4 measurements are scoped to a single replica, batch one, 64 text tokens and one, two or five synthetic tiles. Three warm-ups precede 20 synchronized runs. This isolates encoder cost. Full decision, training, 10-question, export and larger-tier measurements remain pending.

## First hardware measurement

Kaggle private T4 spike version 1 completed on 2026-12-20. PyTorch 2.11.0+cu130 and Transformers 5.20.2 loaded exactly 460,173,504 backbone parameters. Peak bytes count PyTorch allocations on the active GPU. The nearest-rank p95 is observation 19 of 20 in sorted order.

| Tiles | p50 ms | p95 ms | Inputs/s | Peak bytes |
|---:|---:|---:|---:|---:|
| 1 | 51.956 | 57.144 | 18.767 | 973910528 |
| 2 | 64.330 | 65.294 | 15.572 | 996317184 |
| 5 | 115.417 | 116.227 | 8.641 | 1063537152 |

This is a warm synthetic backbone test only. The numbers exclude image preprocessing, decision heads and any server costs.

## Numeric region experiment

The first 0.5B fit localized numeric controls poorly. The next experiment adds a 1,315,456-parameter spatial branch and 9,905-parameter query module, a projected total of 462,319,859 before calibration. A convolutional grid predicts objectness and geometry. Parallel sampling of the twelve highest local peaks supplies a highlight score and six simultaneous decimal character distributions per proposal. All positions are computed directly. No generated tokens or sequential crop requests are involved. Check grid sampling, peak selection and reductions on each native target.

Use the original 4000 training scenes with all numeric controls annotated, plus 1200 additional deterministic layouts with one to six digits. The region validation pack contains the original 240 validation scenes and 120 additional layouts. Text questions in the second training step pair each valid code with a one-digit near miss in the same language. The query branch learns from evidence in the first and final frames. Keep the original head for other questions. Evaluate the combined result separately, including text-only tasks. This is a narrow transfer experiment. No evidence yet establishes recall on natural photographs or real interfaces.

## Corrected candidate

The proposed 647,330,682-parameter model combines the 462,319,859-parameter vision path with the 118,001,731-parameter multilingual branch, 53,313-parameter structured ranker and 66,955,779-parameter [DistilBERT classifier](https://huggingface.co/kweinmeister/distilbert-mnli/tree/4a3a22a828d926b70e82c71519bebc3179327ca0). Recount on Kaggle. Each active encoder processes a shared state once, independent of the number of questions. A mixed request can activate several encoders. Dispatch uses user-visible fields, never benchmark IDs or domain metadata.

The text branch projects a single embedding to intent and safety logits. Gather supported intent names in user order. Unsupported prompts use the general path. Four moderation prompts use imperfect proxies from Civil Comments. Sexual content uses sexual explicitness, hate uses identity attacks, harassment uses insults and violence uses threats. These definitions differ. Report them individually. Other harm categories use the general model. These approximations are unsuitable for production moderation.

The three-way entailment reader uses [MultiNLI class order](https://huggingface.co/datasets/nyu-mll/multi_nli/blob/main/README.md) because the saved class names are generic. Restrict state attention to state tokens. Each question attends to the shared premise and its own hypothesis and classification token. Absolute positions reset per hypothesis. This changes the pretrained attention pattern. Require at least 12 of 18 correct on an original diagnostic and a maximum 0.01 probability drift between isolated and batched hypotheses before proceeding beyond validation. The diagnostic only checks for gross errors.

For directional questions about a single numbered object, use first and last frame proposals. Marginalize relative center displacement over the two independent code matches, weighting the evidence by object and recognition strength. This readout needs no generated tokens. It assumes a fixed camera and cannot distinguish camera movement. All other vision prompts retain the previous heads with corrected decision training.
