# 0.5B supervised follow-up

V3 retains all v2 checkpoints. A 470,935-parameter module brings the expected count to 647,801,617 before temperature scaling. The joint job uses private T4 compute, AdamW in FP32, 25 epochs, 49 updates per epoch, 691 financial examples and 40 visual examples per update. It selects the EMA weights with minimum mean validation cross-entropy over the two tasks. Epoch checkpoints include the optimizer, scheduler, data position and RNG state. Each epoch consumes the complete financial training set and at least one full permutation of the screen training set.

## Limits of the experiment

* The financial readout recognizes a small English vocabulary, explicit currency, percentage and ratio formats, and common accounting formulas. It derives input features from the state and claim, including missing operands, unit-aware differences, rounding uncertainty and comparisons. A learned classifier scores three hypotheses in parallel. No dataset identity, generator category, metadata or target enters inference. Rules can misparse mixed currencies, names, time periods and compound claims. This is a supervised domain task. The original OpenJev comparisons have a different training history.
* The four-action reader samples the left portion of the row selected by the parallel proposal network. It uses the same resized pixels as the backbone. Training uses jittered ground-truth locations. Full evaluation uses the predicted row. High crop accuracy alone cannot establish end-to-end accuracy. The layout and the four English words are specific to the generated desktop task.
* The model scores all candidates at once and gathers outputs by label. The CPU preprocessing and dispatch are parts of the runtime contract. Native export and parity remain pending.

## Predeclared evaluation

The original v2 clean, attack and permutation counts must remain unchanged. Compare the 20 validation cells with v2 before opening calibration. Include the separate 2,033 financial calibration rows in the fit only. Report 2,017 fresh holdout examples separately from the original financial test. The additional finance populations come from disjoint partitions of the official train split. See [v2 results](V2_RESULTS.md) for split counts.

The v3 calibration uses the frozen supervised intent temperature and fits an independent financial temperature on aligned logits. For visual binary questions and object presence the permitted temperature range is 0.9 to 1.1. Leave other distribution temperatures at identity where evidence is sparse or the rubric differs, including moderation proxies. Choice and score confidence temperatures use calibration data only. Track regressions even when a pooled metric improves.

Run the checks and monitoring commands from the repository root in the audited environment. The watcher requires initialized private state, verified upstream packs, a clean Git worktree and a submitted fields job. It stops before promotion.

```sh
export PYTHONPATH=src:scripts
python -B tests/check_fields.py
python -B scripts/submit_student.py v3-fields-05b --launch
python -B scripts/watch_student.py
```

For completed runs, rebuild the reports with `python -B scripts/review_v2.py test v3`. Replaying an evaluation never grants release approval.

## Temporal visibility study

The original binding vector concatenates evidence from the first and last frames. A separate diagnostic for clips with three or more frames uses the median across frames for binary numeric visibility. It keeps both halves of the learned input vector at the median value. The change assumes persistent visibility and could miss briefly visible objects. The original model and its results stay immutable.

After the v3 audit, the private recipe v3-temporal-05b may run if the original fails. Only the two visual heads that feed this readout execute. The study first requires perfect accuracy on 60 validation questions, then measures the 60 calibration and 480 test decisions including attacks. The collector verifies every corresponding original logit within 0.0001, re-estimates only the binary visual temperature from calibration and scores all binary questions, retaining unchanged predictions elsewhere. A study cannot promote the model by itself.
