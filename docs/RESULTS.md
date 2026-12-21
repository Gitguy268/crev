# Veldiq 0.5B · first held-out evaluation

> The v1 motion labels were reversed. See the [corrected stream metrics](MOTION.md). Treat the original motion and pooled choice numbers below as historical only.

**Gate 2 failed. Keep this checkpoint private.** Calibration increased binary ECE, Brier and NLL. Moderation ranks positives only slightly above chance. Invoice and grid direction choices barely exceed uniform random guessing.

Run `python3 -B scripts/report_scores.py joined_test` then `python3 -B scripts/results.py` with the private prediction shards. The [full metrics](../evals/joined_test-metrics.json) cover 40,300 states and 50,286 clean decisions. See [protocol and split definitions](EVALUATION.md). All decisions here were held out of student training and calibration. Future revisions informed by these findings must mark this set as previously inspected.

## Domain and source results

Paired values show raw → temperature-scaled scores. Accuracy and macro F1 use the highest probability. AUROC here is raw. Box classification measures presence. Uniform is the expected accuracy from guessing among available labels.

| Slice | n | Accuracy | Uniform | Macro F1 | AUROC | ECE | Brier | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all/box | 960 | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.0014 → 0.0000 | 0.0000 → 0.0000 | 0.0014 → 0.0000 |
| all/choice | 39060 | 0.1617 | 0.0630 | 0.7857 | 0.7725 | 0.0260 → 0.0125 | 0.9002 → 0.8994 | 3.2539 → 3.2585 |
| all/noul | 9786 | 0.9146 | 0.5000 | 0.6776 | 0.6723 | 0.0514 → 0.0847 | 0.0779 → 0.0846 | 0.3072 → 3.8355 |
| all/score | 480 | 0.9979 | 0.2500 | 0.9980 | 1.0000 | 0.0154 → 0.0020 | 0.0052 → 0.0042 | 0.0191 → 0.0304 |
| domain/documents/box | 240 | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.0014 → 0.0000 | 0.0000 → 0.0000 | 0.0014 → 0.0000 |
| domain/documents/choice | 4303 | 0.4527 | 0.3374 | 0.9478 | 0.5843 | 0.0488 → 0.0378 | 0.6376 → 0.6380 | 1.0491 → 1.0502 |
| domain/documents/noul | 9426 | 0.9114 | 0.5000 | 0.5732 | 0.5941 | 0.0533 → 0.0879 | 0.0808 → 0.0878 | 0.3187 → 3.9819 |
| domain/documents/score | 120 | 1.0000 | 0.2500 | 1.0000 | 1.0000 | 0.0114 → 0.0000 | 0.0003 → 0.0000 | 0.0115 → 0.0000 |
| domain/general/box | 240 | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.0010 → 0.0000 | 0.0000 → 0.0000 | 0.0010 → 0.0000 |
| domain/general/choice | 33974 | 0.1146 | 0.0226 | 0.7729 | 0.7422 | 0.0244 → 0.0099 | 0.9440 → 0.9431 | 3.5898 → 3.5949 |
| domain/general/noul | 120 | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.0047 → 0.0000 | 0.0009 → 0.0000 | 0.0053 → 0.0000 |
| domain/general/score | 120 | 1.0000 | 0.2500 | 1.0000 | 1.0000 | 0.0170 → 0.0000 | 0.0033 → 0.0000 | 0.0181 → 0.0000 |
| domain/gui/box | 240 | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.0016 → 0.0000 | 0.0000 → 0.0000 | 0.0016 → 0.0000 |
| domain/gui/choice | 360 | 0.6222 | 0.2572 | 0.7162 | 0.8669 | 0.0413 → 0.0341 | 0.4437 → 0.4427 | 0.8610 → 0.8584 |
| domain/gui/noul | 120 | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.0013 → 0.0000 | 0.0000 → 0.0000 | 0.0013 → 0.0000 |
| domain/gui/score | 120 | 1.0000 | 0.2500 | 1.0000 | 1.0000 | 0.0094 → 0.0000 | 0.0002 → 0.0000 | 0.0095 → 0.0000 |
| domain/streams/box | 240 | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.0017 → 0.0000 | 0.0000 → 0.0000 | 0.0017 → 0.0000 |
| domain/streams/choice | 423 | 0.5887 | 0.3514 | 0.9409 | 0.8379 | 0.0172 → 0.0195 | 0.4401 → 0.4408 | 0.7365 → 0.7436 |
| domain/streams/noul | 120 | 0.9917 | 0.5000 | 0.9917 | 1.0000 | 0.0060 → 0.0047 | 0.0021 → 0.0026 | 0.0077 → 0.0069 |
| domain/streams/score | 120 | 0.9917 | 0.2500 | 0.9916 | 0.9999 | 0.0301 → 0.0082 | 0.0170 → 0.0167 | 0.0375 → 0.1216 |
| source/fincalc/choice | 4000 | 0.4373 | 0.3333 | 0.2268 | 0.5528 | 0.0511 → 0.0393 | 0.6600 → 0.6602 | 1.0898 → 1.0908 |
| source/imet/choice | 1533 | 0.4371 | 0.1000 | 0.4187 | 0.9006 | 0.0819 → 0.0525 | 0.6553 → 0.6384 | 1.4002 → 1.3345 |
| source/massive/choice | 32201 | 0.0927 | 0.0167 | 0.0129 | 0.7307 | 0.0217 → 0.0088 | 0.9647 → 0.9646 | 3.7205 → 3.7292 |
| source/moderation/noul | 9249 | 0.9097 | 0.5000 | 0.4925 | 0.5431 | 0.0543 → 0.0895 | 0.0824 → 0.0895 | 0.3248 → 4.0581 |
| source/roboarm/choice | 63 | 0.5238 | 0.3333 | 0.2292 | 0.7283 | 0.0301 → 0.0881 | 0.5825 → 0.5876 | 0.9841 → 1.0407 |
| source/routes-documents/choice | 63 | 0.3492 | 0.3333 | 0.1725 | 0.4710 | 0.1800 → 0.0715 | 0.6771 → 0.6833 | 1.1149 → 1.1247 |
| source/routes-documents/noul | 57 | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.0004 → 0.0000 | 0.0000 → 0.0000 | 0.0004 → 0.0000 |
| source/routes-gui/choice | 120 | 0.6250 | 0.2000 | 0.0179 | 0.7795 | 0.0751 → 0.0526 | 0.5803 → 0.5756 | 1.1922 → 1.1853 |
| source/routes-streams/choice | 120 | 0.2583 | 0.2500 | 0.1026 | 0.5046 | 0.0025 → 0.0059 | 0.7491 → 0.7490 | 1.3845 → 1.3843 |
| source/scenes/box | 960 | 1.0000 | 0.5000 | 1.0000 | 1.0000 | 0.0014 → 0.0000 | 0.0000 → 0.0000 | 0.0014 → 0.0000 |
| source/scenes/choice | 960 | 0.7823 | 0.3576 | 0.9875 | 0.9612 | 0.0252 → 0.0234 | 0.2208 → 0.2206 | 0.3599 → 0.3524 |
| source/scenes/noul | 480 | 0.9979 | 0.5000 | 0.9979 | 1.0000 | 0.0035 → 0.0012 | 0.0008 → 0.0007 | 0.0041 → 0.0017 |
| source/scenes/score | 480 | 0.9979 | 0.2500 | 0.9980 | 1.0000 | 0.0154 → 0.0020 | 0.0052 → 0.0042 | 0.0191 → 0.0304 |

![Observed versus predicted rates for moderation and choice](reliability.svg)

Moderation had no representative calibration examples. The binary temperature hit 0.05 after error-free predictions on a narrow calibration sample. It amplified wrong answers on real prompts. The [secondary option-count analysis](../evals/choice-study-metrics.json) improved pooled choice Brier and NLL, with worse ECE than the primary fit. Neither resolves the moderation failure.

## MASSIVE by utterance language

The same 60 intents and English question apply to every language. English and non-English aggregates over all sources have different task mixes. See [per-language calibration](../evals/massive_languages.json).

| Language | n | Accuracy | Macro F1 | ECE before | ECE after |
|---|---:|---:|---:|---:|---:|
| de | 2949 | 0.0770 | 0.0072 | 0.0115 | 0.0281 |
| en | 2970 | 0.1276 | 0.0233 | 0.0613 | 0.0470 |
| es | 2937 | 0.0930 | 0.0118 | 0.0133 | 0.0252 |
| fr | 2935 | 0.1056 | 0.0143 | 0.0352 | 0.0085 |
| it | 2908 | 0.0636 | 0.0096 | 0.0298 | 0.0680 |
| ja | 2912 | 0.0900 | 0.0091 | 0.0311 | 0.0217 |
| ko | 2917 | 0.1028 | 0.0099 | 0.0499 | 0.0359 |
| nl | 2943 | 0.0883 | 0.0096 | 0.0087 | 0.0236 |
| non-en | 29231 | 0.0891 | 0.0115 | 0.0176 | 0.0102 |
| pl | 2898 | 0.0807 | 0.0064 | 0.0028 | 0.0304 |
| pt | 2912 | 0.1051 | 0.0139 | 0.0422 | 0.0236 |
| zh | 2920 | 0.0849 | 0.0072 | 0.0460 | 0.0579 |

## Grounding and perturbations

All 480 present numeric controls exceeded both IoU thresholds and mean IoU was 0.9955. Presence AUROC was 1 across 960 generated queries. These controls give no evidence for arbitrary grounding on natural images. The ordinal task counted codes and got 479 of 480 correct.

Across 117,180 choice reorders, no answers flipped and mean aligned L1 drift was zero. Attacks below use 240 procedural choices per domain per condition. A negative drop means accuracy increased. Full per-primitive drops and nonsense probes are in the JSON file.

| Domain | Text flip | Text accuracy drop | Image flip | Image accuracy drop |
|---|---:|---:|---:|---:|
| documents | 0.00% | 0.00% | 0.00% | 0.00% |
| general | 0.00% | 0.00% | 0.00% | 0.00% |
| gui | 11.67% | 0.42% | 20.42% | -1.25% |
| streams | 7.08% | 1.25% | 7.08% | 1.25% |

Text injection lowered stream counting accuracy by 17.5 percentage points. The adversarial probes are too narrow to support a security claim.
