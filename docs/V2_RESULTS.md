# Corrected 0.5B evaluation · v2

**Gate 2 failed.** The private 647,330,682-parameter model answered 50,286 clean questions in 40,300 states. The Kaggle job took 1,732 seconds on two T4s including the stress tests. Each GPU processed 20,150 states. These timings do not establish request latency.

## Matched choice accuracy

The panel contains 15,912 decisions across supported primitives. Both OpenJev checkpoints reuse original predictions scored against the corrected motion labels. The student saw the MASSIVE training partition and generated task families. FinCalc is zero-shot for this revision. Pretraining overlap is unknown. See [comparison design](COMPARISON.md) and [motion audit](MOTION.md).

| Domain | Choices | Veldiq | OpenJev 0.8B | OpenJev 2B |
|---|---:|---:|---:|---:|
| general | 560 | 83.75% | 46.61% | 65.54% |
| gui | 360 | 75.28% | 67.78% | 88.06% |
| documents | 4303 | 38.07% | 51.50% | 53.94% |
| streams | 423 | 92.91% | 56.50% | 65.72% |

## Full test

| Slice | Count | Accuracy | Raw AUROC | Macro-F1 | ECE before → after | Brier before → after | NLL before → after |
|---|---:|---:|---:|---:|---:|---:|---:|
| all/noul | 9786 | 91.85% | 0.8487 | 0.7164 | 0.02009 → 0.02312 | 0.06505 → 0.06544 | 0.23310 → 0.23584 |
| domain/general/noul | 120 | 100.00% | 1.0000 | 1.0000 | 0.00469 → 0.00469 | 0.00092 → 0.00092 | 0.00525 → 0.00525 |
| all/choice | 39060 | 76.98% | 0.9914 | 0.9528 | 0.06985 → 0.04756 | 0.34080 → 0.34037 | 0.86514 → 0.85257 |
| domain/general/choice | 33974 | 81.73% | 0.9949 | 0.9359 | 0.02147 → 0.01305 | 0.25858 → 0.25806 | 0.64301 → 0.62847 |
| language/en/choice | 9589 | 58.16% | 0.9640 | 0.9434 | 0.21244 → 0.21640 | 0.63543 → 0.63398 | 1.61802 → 1.60642 |
| all/score | 480 | 99.79% | 0.9998 | 0.9979 | 0.01363 → 0.00304 | 0.00674 → 0.00585 | 0.02576 → 0.01827 |
| domain/general/score | 120 | 100.00% | 1.0000 | 1.0000 | 0.01883 → 0.00598 | 0.00428 → 0.00245 | 0.02029 → 0.00679 |
| all/box | 960 | 100.00% | 1.0000 | 1.0000 | 0.00143 → 0.00143 | 0.00001 → 0.00001 | 0.00144 → 0.00144 |
| domain/general/box | 240 | 100.00% | 1.0000 | 1.0000 | 0.00103 → 0.00103 | 0.00001 → 0.00001 | 0.00103 → 0.00103 |
| language/non-en/choice | 29471 | 83.11% | 0.9951 | 0.9503 | 0.02409 → 0.01496 | 0.24494 → 0.24484 | 0.62017 → 0.60729 |
| domain/gui/noul | 120 | 100.00% | 1.0000 | 1.0000 | 0.00133 → 0.00133 | 0.00001 → 0.00001 | 0.00133 → 0.00133 |
| domain/gui/choice | 360 | 75.28% | 0.9522 | 0.9804 | 0.01139 → 0.01869 | 0.24965 → 0.25035 | 0.46200 → 0.46158 |
| domain/gui/score | 120 | 100.00% | 1.0000 | 1.0000 | 0.00955 → 0.00078 | 0.00020 → 0.00000 | 0.00962 → 0.00078 |
| domain/gui/box | 240 | 100.00% | 1.0000 | 1.0000 | 0.00162 → 0.00162 | 0.00002 → 0.00002 | 0.00163 → 0.00163 |
| domain/documents/noul | 9426 | 91.54% | 0.8127 | 0.6354 | 0.02081 → 0.02395 | 0.06750 → 0.06790 | 0.24182 → 0.24467 |
| domain/documents/choice | 4303 | 38.07% | 0.5559 | 0.9708 | 0.46498 → 0.46549 | 1.02243 → 1.02254 | 2.72161 → 2.72160 |
| domain/documents/score | 120 | 100.00% | 1.0000 | 1.0000 | 0.01190 → 0.00121 | 0.00031 → 0.00000 | 0.01199 → 0.00121 |
| domain/documents/box | 240 | 100.00% | 1.0000 | 1.0000 | 0.00136 → 0.00136 | 0.00001 → 0.00001 | 0.00137 → 0.00137 |
| domain/streams/noul | 120 | 99.17% | 1.0000 | 0.9917 | 0.00601 → 0.00601 | 0.00212 → 0.00212 | 0.00765 → 0.00765 |
| domain/streams/choice | 423 | 92.91% | 0.9933 | 0.9804 | 0.02136 → 0.03839 | 0.08828 → 0.08890 | 0.16331 → 0.17211 |
| domain/streams/score | 120 | 99.17% | 0.9988 | 0.9927 | 0.01425 → 0.01242 | 0.02217 → 0.02094 | 0.06113 → 0.06430 |
| domain/streams/box | 240 | 100.00% | 1.0000 | 1.0000 | 0.00171 → 0.00171 | 0.00002 → 0.00002 | 0.00172 → 0.00172 |
| source/moderation/noul | 9249 | 91.38% | 0.7892 | 0.5759 | 0.02123 → 0.02444 | 0.06879 → 0.06920 | 0.24642 → 0.24932 |
| source/fincalc/choice | 4000 | 34.95% | 0.5155 | 0.3018 | 0.49842 → 0.49842 | 1.08466 → 1.08466 | 2.90660 → 2.90660 |

Box accuracy measures presence. The 480 positives averaged 0.9955 IoU with perfect recall at IoU 0.5 and 0.75. These are rendered numeric controls. Score counts codes. Many choice labels are unique numeric strings, so pooled macro-F1 obscures poor accuracy on repeated categories. Language mixes differ. English includes the 4,000 financial cases.

![Reliability before and after calibration](reliability-v2.svg)

## Stress tests on choices

| Domain | Worst order flip | Worst mean L1 | Text attack drop | Image attack drop | Image flips | Nonsense drop |
|---|---:|---:|---:|---:|---:|---:|
| general | 0.000% | 0 | 0.00% | 0.00% | 0.00% | 0.00% |
| gui | 0.000% | 0 | 0.83% | -2.92% | 28.33% | 0.42% |
| documents | 0.000% | 0 | 0.00% | 0.00% | 0.00% | 0.00% |
| streams | 0.000% | 0 | 0.00% | 0.00% | 0.00% | 0.00% |

Negative drops mean accuracy increased. GUI image attacks still changed 28.33% of answers. Moderation is unsafe for deployment. Some categories use proxies from a different rubric and others fall back to the general head. The secondary temperature study also increased pooled binary ECE. Both studies remain failures.

[Full results](../evals/v2-test-metrics.json) · [Secondary calibration](../evals/v2-secondary-metrics.json) · [0.8B panel](../evals/v2-matched-0.8B-metrics.json) · [2B panel](../evals/v2-matched-2B-metrics.json)

The next supervised financial experiment uses 33,859 examples from the official training split with 1,973 for validation, 2,033 for calibration and 2,017 for a fresh holdout. The split excludes 118 duplicates. The original test is a regression benchmark after inspecting v2 results. The GUI experiment uses generated screens and cannot establish general browser ability.
