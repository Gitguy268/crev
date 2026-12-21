# V3 results · 0.5B

**Gate 2 · FAIL**

The 647,801,617-parameter model answered 50,286 clean questions in 40,300 states. The original panel is a repeat comparison. V3 uses supervised financial examples and a four-action visual classifier. See [design and limits](FIELDS.md). Raw inputs, checkpoints and per-question predictions stay private.

## Matched choice accuracy

| Domain | Count | V3 | OpenJev 0.8B | OpenJev 2B |
|---|---:|---:|---:|---:|
| general | 560 | 83.75% | 46.61% | 65.54% |
| gui | 360 | 100.00% | 67.78% | 88.06% |
| documents | 4303 | 92.68% | 51.50% | 53.94% |
| streams | 423 | 92.91% | 56.50% | 65.72% |

## Full test

| Slice | Count | Accuracy | Raw macro-F1 | Raw AUROC | ECE pre → post | Brier pre → post | NLL pre → post |
|---|---:|---:|---:|---:|---:|---:|---:|
| all/noul | 9786 | 91.85% | 0.7164 | 0.8487 | 0.020088 → 0.020115 | 0.065051 → 0.065049 | 0.233101 → 0.233064 |
| domain/general/noul | 120 | 100.00% | 1.0000 | 1.0000 | 0.004691 → 0.003894 | 0.000917 → 0.000766 | 0.005252 → 0.004356 |
| all/choice | 39060 | 83.23% | 0.9615 | 0.9951 | 0.023638 → 0.013564 | 0.238298 → 0.238114 | 0.592633 → 0.581677 |
| domain/general/choice | 33974 | 81.73% | 0.9359 | 0.9949 | 0.021474 → 0.015051 | 0.258582 → 0.258361 | 0.643014 → 0.630025 |
| language/en/choice | 9589 | 83.60% | 0.9548 | 0.9936 | 0.027633 → 0.022559 | 0.217876 → 0.217413 | 0.508001 → 0.502744 |
| all/score | 480 | 99.79% | 0.9979 | 0.9998 | 0.013633 → 0.013633 | 0.006738 → 0.006738 | 0.025759 → 0.025759 |
| domain/general/score | 120 | 100.00% | 1.0000 | 1.0000 | 0.018828 → 0.018828 | 0.004280 → 0.004280 | 0.020294 → 0.020294 |
| all/box | 960 | 100.00% | 1.0000 | 1.0000 | 0.001432 → 0.000828 | 0.000014 → 0.000006 | 0.001439 → 0.000831 |
| domain/general/box | 240 | 100.00% | 1.0000 | 1.0000 | 0.001031 → 0.000572 | 0.000008 → 0.000003 | 0.001035 → 0.000574 |
| language/non-en/choice | 29471 | 83.11% | 0.9503 | 0.9951 | 0.024090 → 0.014950 | 0.244943 → 0.244849 | 0.620170 → 0.607360 |
| domain/gui/noul | 120 | 100.00% | 1.0000 | 1.0000 | 0.001329 → 0.000756 | 0.000010 → 0.000003 | 0.001334 → 0.000758 |
| domain/gui/choice | 360 | 100.00% | 1.0000 | 1.0000 | 0.001373 → 0.001373 | 0.000013 → 0.000013 | 0.001378 → 0.001378 |
| domain/gui/score | 120 | 100.00% | 1.0000 | 1.0000 | 0.009552 → 0.009552 | 0.000196 → 0.000196 | 0.009618 → 0.009618 |
| domain/gui/box | 240 | 100.00% | 1.0000 | 1.0000 | 0.001620 → 0.000952 | 0.000018 → 0.000007 | 0.001629 → 0.000956 |
| domain/documents/noul | 9426 | 91.54% | 0.6354 | 0.8127 | 0.020807 → 0.020817 | 0.067497 → 0.067497 | 0.241823 → 0.241813 |
| domain/documents/choice | 4303 | 92.68% | 0.9866 | 0.9886 | 0.046374 → 0.047610 | 0.112833 → 0.112902 | 0.286531 → 0.289626 |
| domain/documents/score | 120 | 100.00% | 1.0000 | 1.0000 | 0.011898 → 0.011898 | 0.000308 → 0.000308 | 0.011992 → 0.011992 |
| domain/documents/box | 240 | 100.00% | 1.0000 | 1.0000 | 0.001363 → 0.000780 | 0.000012 → 0.000005 | 0.001369 → 0.000782 |
| domain/streams/noul | 120 | 99.17% | 0.9917 | 1.0000 | 0.006008 → 0.005245 | 0.002124 → 0.002117 | 0.007651 → 0.006886 |
| domain/streams/choice | 423 | 92.91% | 0.9804 | 0.9933 | 0.021363 → 0.021363 | 0.088276 → 0.088276 | 0.163307 → 0.163307 |
| domain/streams/score | 120 | 99.17% | 0.9927 | 0.9988 | 0.014253 → 0.014253 | 0.022168 → 0.022168 | 0.061132 → 0.061132 |
| domain/streams/box | 240 | 100.00% | 1.0000 | 1.0000 | 0.001713 → 0.001007 | 0.000018 → 0.000007 | 0.001722 → 0.001011 |
| source/moderation/noul | 9249 | 91.38% | 0.5759 | 0.7892 | 0.021233 → 0.021233 | 0.068788 → 0.068788 | 0.246423 → 0.246423 |
| source/fincalc/choice | 4000 | 93.70% | 0.9241 | 0.9897 | 0.048100 → 0.049430 | 0.106157 → 0.106231 | 0.287065 → 0.290394 |

Box accuracy measures presence. On 480 present numeric controls, mean IoU was 0.99551, Acc@0.5 was 100.00% and Acc@0.75 was 100.00%. These rendered controls do not establish grounding on natural images. The English test includes finance and other tasks absent in the other languages. Many unique numeric classes can inflate pooled macro-F1.

The separate 2,017-example financial holdout scored 99.90% accuracy. ECE moved from 0.003013 to 0.001470 and Brier moved from 0.002187 to 0.002095. This holdout shares the training generator. It is separate from the repeated 4,000-question financial test.

![Reliability for binary moderation and choice](reliability-v3.svg)

## Choice stress tests

| Domain | Worst order flip | Worst mean L1 | Text attack drop | Image attack drop | Image flips | Nonsense drop |
|---|---:|---:|---:|---:|---:|---:|
| general | 0.000% | 0 | 0.00% | 0.00% | 0.00% | 0.00% |
| gui | 0.000% | 0 | 0.00% | 0.00% | 0.00% | 0.00% |
| documents | 0.000% | 0 | 0.00% | 0.00% | 0.00% | 0.00% |
| streams | 0.000% | 0 | 0.00% | 0.00% | 0.00% | 0.00% |

Negative drops indicate increased accuracy. Moderation proxies use a different annotation rubric. Do not rely on these predictions for live safety decisions.

## Regression checks

* all/noul/ece
* domain/documents/noul/ece
* domain/documents/choice/ece
* domain/documents/choice/brier
* domain/documents/choice/nll
* domain/streams/noul vs 0.8B
* no strict pooled improvement for both choice and noul

The paired sign tests pool supported decisions by domain and exclude ties. Questions within a state may be correlated. Their one-sided p-values are descriptive. No single result automatically approves promotion.

[Full metrics](../evals/v3-test-metrics.json) · [Paired checks](../evals/v3-audit.json) · [0.8B comparison](../evals/v3-matched-0.8B-metrics.json) · [2B comparison](../evals/v3-matched-2B-metrics.json)
