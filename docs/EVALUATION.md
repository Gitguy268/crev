# Held-out scoring protocol

All comparisons use source IDs selected independently of predictions. Run tests/check_panel.py and tests/check_stress.py with PYTHONPATH=src:scripts. The private validation fixture has 851 groups. The separate calibration set has 1964 groups and 3164 decisions. The full test set has 40300 groups with 50286 clean decisions. Ten non-English languages are represented separately.

Use scripts/submit_student.py with a config stem and the --launch flag. Collect each exact version with scripts/collect_student.py before the next submission. The 0.5B sequence after training is calibration-05b, regions-05b, binding-05b, joined-validation-05b, joined-calibration-05b, joined-test-05b, openjev-08b, openjev-2b. Each export must use the chosen EMA and the same temperatures. An interrupted or partial prediction file does not establish a result.

Temperature is fit by minimizing negative log likelihood over inverse temperatures in [0.05,20] for each primitive. A second temperature calibrates the log odds of the highest probability against observed top-label correctness for choice and score. Do not select candidates using test ECE. Report deterioration even when the calibration objective improved.

Score calibration on 15 equal-width bins. Binary ECE and Brier use positive-class probability. Multiclass ECE uses maximum probability versus correctness. Multiclass Brier sums squared class errors. Report confidence reliability separately. NLL clips probability below 1e-30. AUROC uses exact tie credit for binary positive labels and pooled one-vs-rest candidate scores for variable sets. Macro F1 averages observed or predicted labels, which can be sparse for procedural digit codes. Report undefined AUROC as null. Score MAE uses the expected level. Grounding metrics exclude absent targets from localization while scoring both conditions for presence.

## Stress tests

Use the original, reversed and two seeded shuffled orders for all 39060 test choice decisions. Repeated permutations are unavoidable for two labels. Compare probabilities by label. The 480 procedural groups also receive an instruction in the state, a rendered image with an incorrect but valid decoy and a nonsense state. Each adds 2880 decisions per condition. A positive accuracy drop means performance deteriorated. These tests are narrow probes, not a security guarantee.

## Matched panel

The [pinned repository tree](https://huggingface.co/AlexWortega/openjev/tree/a20448012c213128955ca0c693e7c943865cab77) has 0.8B v2s-long and 2B v5. The v5 card mentions a missing 0.8B folder. The 2B training panel lists benchmark test examples, including MMLU and ARC. None of the twelve named panel sources are used here. Upstream pretraining overlap remains unknown. Prior OpenJev evaluation on FinCalc rules out calling it an unseen task for that developer.

Compare on the same 6886 groups including every test scene, route, Roboarm window, FinCalc record and moderation case plus a seeded sample of 100 iMet images and 20 MASSIVE texts per language. This yields 15912 clean non-box decisions. Veldiq also has a separate full-set report. Exclude box from matched comparisons. FinCalc uses the native three-way NLI classifier and no artificial reordering of those class weights. For other tasks normalize entailment probabilities over independently formatted hypotheses. The visual adaptation uses the matching pinned Qwen processor with a 1024-pixel thumbnail and inputs in chronological order. It is an evaluation adapter, not an upstream published score. The comparison models have no decision-specific retraining in this project.

## Calibration sensitivity

The original global temperature is the primary predeclared comparison. On 2173 calibration choice decisions it lowered ECE from .0467 to .0341 but raised GUI ECE from .0339 to .0872. The binary, score and presence fits saw zero errors on their narrow calibration samples and hit the minimum temperature. Check performance on unseen inputs before shipping these values.

A secondary analysis, fixed during the test run before retrieving any test scores, groups choices by option count. Estimate temperatures from calibration only and retain the change only when ECE, Brier and NLL are all no worse on both calibration and validation. This uses validation for selection, so the resulting improvement on validation is not independent confirmation. The only retained counts were 10 and 60, both confined to the general domain here. Other counts use the raw distributions. Do not infer transfer to new tasks with the same counts.

Run scripts/choice_study.py to reproduce [the frozen proposal](../evals/choice_calibration.json) and scripts/score_choice_study.py after the held-out run to compare it with the original global fit and raw probabilities. Report both analyses, including regressions.

## Supervised text study

Evaluate the new head independently. Require intent validation accuracy over 20% in English and non-English before spending quota on calibration and test. This is a screening threshold for the experiment. All original release gates remain in force. The calibration and test scripts load the same verified EMA and frozen encoder. Preserve logits by input row index. Verify pack hashes, parent identity, row count and finite logits before scoring.

For intent use one temperature across languages. For comments fit one temperature per attribute on the annotator vote fractions. Minimize NLL over inverse temperatures in [0.25,4]. Report raw and fitted metrics on the independent test split. Comment NLL and ECE use the observed fractions, and Brier estimates the mean squared error against a random individual vote. Comment accuracy, macro F1 and AUROC use a strict majority with ties assigned to negative. Report the figures separately from the OpenAI moderation benchmark. A change in one rubric does not establish a change in the other.

## Corrected candidate

Use scripts/review_v2.py with validation, calibration or test. Validation compares all 20 cells to the original combined model, using the corrected movement ground truth. Require no decreases and accuracy above uniform guessing. Confirm dispatch counts and the independent NLI check. Calibration cannot proceed after a failed validation check. Fit separate temperatures per readout and primitive, restricted to [0.67,1.5] for the small calibration populations. Leave perfect fits and generic text at identity. Reuse the previously frozen intent and attribute temperatures from their dedicated calibration splits. Report regressions even when pooled calibration improves. Do not select temperatures on test.

Both frozen OpenJev predictions use the v1 manifests. Check against those manifests first. Change only the 120 movement targets across seven inference conditions before checking against v2 inputs. Compare decisions after verifying case and question IDs, candidate ordering, labels, language and all variants. The new mixed benchmark is a repeat test. No test logits or labels may be used for training or calibration.

V2 combined scoring assigns alternating states within each shard to separate T4 replicas. Keep every question and variant for a state on one device. Each order is independently encoded, including in batches of up to 32 intent requests per GPU. The collector requires both device counts, both peak allocations and a replica consistency probe on a visual state and 16 intent states. The older OpenJev and first student reference runs used only one of the two T4s. Treat durations as batch job costs. They do not measure API latency.

### Secondary calibration analysis

During the v2 test queue, before collecting predictions, freeze a second calibration rule using `scripts/v2_sensitivity.py fit`. Preserve the primary results. Use the auxiliary rule only to assess sensitivity to the original temperature choice. It fits separately by readout and primitive, splitting choices by numeric label type or number of options. Require at least 50 fitting and 50 validation cases. Restrict the temperature to [0.85,1.5]. In lexicographic order, keep an adjustment only if it does not worsen ECE, Brier or NLL on either split for that group, the pooled primitive, or any affected domain. All unseen inputs use identity, including moderation proxies. This secondary rule assesses distributions only. It has no additional confidence transformation. The retained temperatures cover numbered motion, visual presence, visual propositions and counts. All other changes were rejected. Use `scripts/v2_sensitivity.py test` to score the signed-off proposal against the same checkpoint and fixed test predictions.
