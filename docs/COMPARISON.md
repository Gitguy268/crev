# Matched comparisons

> The v1 motion labels were reversed. See the [corrected stream metrics](MOTION.md). Treat the original motion and pooled choice numbers below as historical only.

Each adapter sees the same 15,912 clean decisions across 6,886 states. The table compares the original 462,319,859-parameter checkpoint to each separately evaluated baseline. The protocol is documented in [Evaluation](EVALUATION.md). Reproduce with `python3 -B scripts/matched.py 0.8B`, the corresponding 2B command and `python3 -B scripts/comparison.py` after collecting the predictions.

A positive difference favors Veldiq. The generated scenes and routes reuse training templates. Moderation and FinCalc were evaluation-only for the student. The remaining real-data tasks have training examples from separate splits. Accuracy alone is misleading for imbalanced labels. No box comparisons are available.

## OpenJev 0.8B

[Full metrics](../evals/matched-0.8B-metrics.json) · [Baseline results](../evals/0.8B-metrics.json)

| Slice | n | Veldiq accuracy | Baseline accuracy | Difference | Veldiq F1 | Baseline F1 | Veldiq AUROC | Baseline AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| domain/documents/choice | 4303 | 45.27% | 51.50% | -6.23% | 0.9478 | 0.9642 | 0.5844 | 0.7353 |
| domain/documents/noul | 9426 | 91.14% | 69.35% | +21.79% | 0.5732 | 0.5722 | 0.5941 | 0.8732 |
| domain/documents/score | 120 | 100.00% | 80.00% | +20.00% | 1.0000 | 0.8061 | 1.0000 | 0.9545 |
| domain/general/choice | 560 | 55.36% | 46.61% | +8.75% | 0.7929 | 0.3197 | 0.8924 | 0.9626 |
| domain/general/noul | 120 | 100.00% | 99.17% | +0.83% | 1.0000 | 0.9917 | 1.0000 | 0.9936 |
| domain/general/score | 120 | 100.00% | 89.17% | +10.83% | 1.0000 | 0.8887 | 1.0000 | 0.9795 |
| domain/gui/choice | 360 | 62.22% | 67.78% | -5.56% | 0.7162 | 0.6301 | 0.8666 | 0.7593 |
| domain/gui/noul | 120 | 100.00% | 100.00% | +0.00% | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| domain/gui/score | 120 | 100.00% | 39.17% | +60.83% | 1.0000 | 0.3688 | 1.0000 | 0.6199 |
| domain/streams/choice | 423 | 58.87% | 60.76% | -1.89% | 0.9409 | 0.9429 | 0.8375 | 0.7849 |
| domain/streams/noul | 120 | 99.17% | 100.00% | -0.83% | 0.9917 | 1.0000 | 1.0000 | 1.0000 |
| domain/streams/score | 120 | 99.17% | 72.50% | +26.67% | 0.9916 | 0.6756 | 0.9998 | 0.9305 |
| source/fincalc/choice | 4000 | 43.73% | 50.45% | -6.73% | 0.2268 | 0.4921 | 0.5531 | 0.7266 |
| source/imet/choice | 100 | 46.00% | 41.00% | +5.00% | 0.4522 | 0.4579 | 0.9209 | 0.8897 |
| source/massive/choice | 220 | 10.91% | 61.36% | -50.45% | 0.0103 | 0.5598 | 0.7347 | 0.9699 |
| source/moderation/noul | 9249 | 90.97% | 69.05% | +21.93% | 0.4925 | 0.5635 | 0.5431 | 0.8847 |
| source/roboarm/choice | 63 | 52.38% | 52.38% | +0.00% | 0.2292 | 0.2292 | 0.7323 | 0.5747 |
| source/routes-documents/choice | 63 | 34.92% | 65.08% | -30.16% | 0.1725 | 0.5619 | 0.4710 | 0.7459 |
| source/routes-documents/noul | 57 | 100.00% | 54.39% | +45.61% | 1.0000 | 0.3523 | 1.0000 | 0.8983 |
| source/routes-gui/choice | 120 | 62.50% | 11.67% | +50.83% | 0.0179 | 0.0724 | 0.7788 | 0.4093 |
| source/routes-streams/choice | 120 | 25.83% | 29.17% | -3.33% | 0.1026 | 0.1290 | 0.5044 | 0.7614 |
| source/scenes/choice | 960 | 78.23% | 68.85% | +9.38% | 0.9875 | 0.6905 | 0.9612 | 0.8544 |
| source/scenes/noul | 480 | 99.79% | 99.79% | +0.00% | 0.9979 | 0.9979 | 1.0000 | 0.9988 |
| source/scenes/score | 480 | 99.79% | 70.21% | +29.58% | 0.9980 | 0.7052 | 1.0000 | 0.9084 |

## OpenJev 2B

[Full metrics](../evals/matched-2B-metrics.json) · [Baseline results](../evals/2B-metrics.json)

| Slice | n | Veldiq accuracy | Baseline accuracy | Difference | Veldiq F1 | Baseline F1 | Veldiq AUROC | Baseline AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| domain/documents/choice | 4303 | 45.27% | 53.94% | -8.67% | 0.9478 | 0.9679 | 0.5844 | 0.7536 |
| domain/documents/noul | 9426 | 91.14% | 80.80% | +10.34% | 0.5732 | 0.6637 | 0.5941 | 0.9107 |
| domain/documents/score | 120 | 100.00% | 96.67% | +3.33% | 1.0000 | 0.9636 | 1.0000 | 0.9967 |
| domain/general/choice | 560 | 55.36% | 65.54% | -10.18% | 0.7929 | 0.4780 | 0.8924 | 0.9771 |
| domain/general/noul | 120 | 100.00% | 96.67% | +3.33% | 1.0000 | 0.9666 | 1.0000 | 0.9981 |
| domain/general/score | 120 | 100.00% | 85.00% | +15.00% | 1.0000 | 0.8488 | 1.0000 | 0.9346 |
| domain/gui/choice | 360 | 62.22% | 88.06% | -25.83% | 0.7162 | 0.7548 | 0.8666 | 0.9739 |
| domain/gui/noul | 120 | 100.00% | 95.83% | +4.17% | 1.0000 | 0.9583 | 1.0000 | 0.9986 |
| domain/gui/score | 120 | 100.00% | 78.33% | +21.67% | 1.0000 | 0.7701 | 1.0000 | 0.9149 |
| domain/streams/choice | 423 | 58.87% | 64.78% | -5.91% | 0.9409 | 0.9541 | 0.8375 | 0.8860 |
| domain/streams/noul | 120 | 99.17% | 99.17% | +0.00% | 0.9917 | 0.9917 | 1.0000 | 0.9997 |
| domain/streams/score | 120 | 99.17% | 82.50% | +16.67% | 0.9916 | 0.8324 | 0.9998 | 0.9590 |
| source/fincalc/choice | 4000 | 43.73% | 52.28% | -8.55% | 0.2268 | 0.5128 | 0.5531 | 0.7393 |
| source/imet/choice | 100 | 46.00% | 88.00% | -42.00% | 0.4522 | 0.7692 | 0.9209 | 0.9868 |
| source/massive/choice | 220 | 10.91% | 68.18% | -57.27% | 0.0103 | 0.6231 | 0.7347 | 0.9741 |
| source/moderation/noul | 9249 | 90.97% | 80.64% | +10.34% | 0.4925 | 0.6516 | 0.5431 | 0.9080 |
| source/roboarm/choice | 63 | 52.38% | 33.33% | +19.05% | 0.2292 | 0.1667 | 0.7323 | 0.6271 |
| source/routes-documents/choice | 63 | 34.92% | 65.08% | -30.16% | 0.1725 | 0.5357 | 0.4710 | 0.7523 |
| source/routes-documents/noul | 57 | 100.00% | 71.93% | +28.07% | 1.0000 | 0.7039 | 1.0000 | 0.6886 |
| source/routes-gui/choice | 120 | 62.50% | 64.17% | -1.67% | 0.0179 | 0.0878 | 0.7788 | 0.8162 |
| source/routes-streams/choice | 120 | 25.83% | 62.50% | -36.67% | 0.1026 | 0.5384 | 0.5044 | 0.8975 |
| source/scenes/choice | 960 | 78.23% | 76.67% | +1.56% | 0.9875 | 0.7718 | 0.9612 | 0.9495 |
| source/scenes/noul | 480 | 99.79% | 97.29% | +2.50% | 0.9979 | 0.9729 | 1.0000 | 0.9991 |
| source/scenes/score | 480 | 99.79% | 85.62% | +14.17% | 0.9980 | 0.8563 | 1.0000 | 0.9568 |

## Separate text study

This study assesses a specialized intent and comment classifier trained after the first held-out results. MASSIVE is a repeat test. Civil Comments is a distinct holdout, with different attributes from the moderation comparison. These scores cannot replace the original moderation results. The combined model still requires a new end-to-end evaluation.

[Test metrics](../evals/text_test-metrics.json) · [Calibration fit](../evals/text_calibration-metrics.json). Paired scores show raw → temperature-scaled values. AUROC here is raw. See [scoring conventions](EVALUATION.md).

| Task | n | Accuracy | Macro F1 | AUROC | ECE | Brier | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| intent | 32201 | 83.30% | 0.7863 | 0.9953 | 0.02471 → 0.01459 | 0.24264 → 0.24240 | 0.61484 → 0.60114 |
| intent/de | 2949 | 82.16% | 0.7766 | 0.9949 | 0.02565 → 0.02240 | 0.25626 → 0.25682 | 0.64511 → 0.63485 |
| intent/en | 2970 | 86.53% | 0.8246 | 0.9969 | 0.03304 → 0.01640 | 0.20020 → 0.19861 | 0.51320 → 0.49174 |
| intent/es | 2937 | 83.49% | 0.8051 | 0.9953 | 0.03696 → 0.01235 | 0.24365 → 0.24176 | 0.61704 → 0.59746 |
| intent/fr | 2935 | 84.19% | 0.8174 | 0.9957 | 0.02719 → 0.01445 | 0.22521 → 0.22507 | 0.57557 → 0.56170 |
| intent/it | 2908 | 83.15% | 0.7902 | 0.9952 | 0.03544 → 0.01532 | 0.24235 → 0.24103 | 0.62156 → 0.60260 |
| intent/ja | 2912 | 82.90% | 0.7703 | 0.9956 | 0.03338 → 0.01716 | 0.24806 → 0.24705 | 0.60644 → 0.59471 |
| intent/ko | 2917 | 81.04% | 0.7493 | 0.9936 | 0.02426 → 0.02997 | 0.28056 → 0.28205 | 0.71021 → 0.70162 |
| intent/nl | 2943 | 84.54% | 0.8001 | 0.9957 | 0.03297 → 0.02558 | 0.23260 → 0.23312 | 0.58754 → 0.57286 |
| intent/pl | 2898 | 82.85% | 0.7833 | 0.9944 | 0.02490 → 0.02584 | 0.25109 → 0.25181 | 0.64824 → 0.63859 |
| intent/pt | 2912 | 83.28% | 0.7955 | 0.9954 | 0.03010 → 0.01562 | 0.23615 → 0.23538 | 0.59974 → 0.58716 |
| intent/zh | 2920 | 82.16% | 0.7898 | 0.9948 | 0.03184 → 0.02773 | 0.25376 → 0.25463 | 0.64074 → 0.63153 |
| intent/non-en | 29231 | 82.98% | 0.7822 | 0.9951 | 0.02424 → 0.01510 | 0.24695 → 0.24686 | 0.62517 → 0.61225 |
| toxicity | 96742 | 95.09% | 0.6976 | 0.9096 | 0.01211 → 0.00447 | 0.07655 → 0.07639 | 0.26454 → 0.26392 |
| severe_toxicity | 96742 | 100.00% | 1.0000 | undefined | 0.00129 → 0.00017 | 0.00459 → 0.00459 | 0.02727 → 0.02716 |
| obscene | 96742 | 99.56% | 0.5103 | 0.8653 | 0.00334 → 0.00084 | 0.01327 → 0.01325 | 0.06371 → 0.06343 |
| threat | 96742 | 99.86% | 0.6233 | 0.9766 | 0.00233 → 0.00034 | 0.00844 → 0.00843 | 0.04207 → 0.04184 |
| insult | 96742 | 96.37% | 0.7170 | 0.9289 | 0.01224 → 0.00515 | 0.06189 → 0.06173 | 0.22045 → 0.21975 |
| identity_attack | 96742 | 99.53% | 0.5773 | 0.9672 | 0.00602 → 0.00126 | 0.01959 → 0.01952 | 0.08366 → 0.08303 |
| sexual_explicit | 96742 | 99.81% | 0.5793 | 0.9513 | 0.00182 → 0.00057 | 0.00597 → 0.00596 | 0.03034 → 0.03021 |

The intent temperature improved pooled Brier but worsened it for German, Korean, Dutch, Polish and Chinese. ECE increased for Korean and Polish. The severe toxicity split contains zero positive majorities, so its AUROC is undefined and its single-class F1 does not demonstrate detection ability. Other comment attributes are also imbalanced. Inspect macro F1 alongside accuracy.
