# Phase 1 data record

Only use the pinned inputs in [the registry](../licenses.json). Data stays outside Git. Set up Python with the versions listed in the [audit](../LICENSE_AUDIT.md). From the root on SDrive run

```sh
python3 -B scripts/fetch_data.py
python3 -B scripts/public_pools.py
python3 -B scripts/scenes.py
python3 -B scripts/routes.py
python3 -B scripts/verify_data.py
python3 -B scripts/pack_teacher.py
```

The first command checks source hashes or upstream blob identities. The storage helper verifies the external mount, write access and 25 GB reserve. The renderer uses Roboto Regular. The teacher input digest must agree with the value pinned in the private Kaggle script.

## Observed pool sizes

| Source | Train | Calibration | Validation | Test |
|---|---:|---:|---:|---:|
| MASSIVE utterances |119685|11141|10538|32201|
| iMet images |1516|777|801|1533|
| Roboarm windows |318|107|111|63|
| FinCalc NLI |0|0|0|4000|
| Moderation prompts |0|0|0|1663|
| Procedural groups |4000|240|240|480|

* MASSIVE preserves official splits. A hash of the shared source ID assigns all translations from dev to calibration or validation. The 60 intents come from train only. The utterance is localized and the intent question is English.
* iMet uses the first Parquet shard per official split and ten known catalog classes. Group IDs partition validation. The sample is restricted and uneven. Do not compare it to full iMet scores.
* Roboarm uses shards 0, 5 and 10 for training, 15 for calibration, 20 for validation and 25 for testing. Three front-camera views 200 ms apart predict the change from observed aperture to commanded aperture 400 ms later. No future pixels or commands are inputs. Differences up to 3 mm count as hold. Test has only five simulated episodes. Report per-class support.
* FinCalc test is evaluation only. The baseline author reports prior evaluation. No upstream zero-shot claim.
* OpenAI moderation test has 1680 rows. Merge matching normalized prompts, omit unknown categories and omit conflicting labels. Only use the grouped subset under its own name. No examples are included in Git.
* The procedural set has 1000 training groups per domain. Each group carries all four primary questions. Half the groups are English, each of ten additional languages contributes 5%. An extra English question per group covers changed highlights, GUI action routing, invoice thresholds or tracking direction. Hold these auxiliary probes separate from balanced results. Frame numbers are zero-based. The final frame is the reference for primary prompts.

The integrity check compares normalized text hashes, original iMet bytes, simulated camera frame hashes, procedural RGB hashes and source IDs across the four splits. The stored manifest includes SHA256 digests of all shards. Exact overlap was zero on this build. This does not exclude semantic near duplicates, shared procedural layouts, or overlap with foundation pretraining. Treat template results as in-distribution. The public pools are supplementary and highly imbalanced. Never concatenate them into an unweighted training set.

## Golden and stress inputs

The parity file has 256 distinct test states, 64 per domain and 128 each in English and other languages. Each state includes four primary questions. The stress file indexes all 480 test groups with original, reversed and two shuffled orders, unrelated text, an incorrect answer instruction and the hashes of attacked images. Two-option questions have only two distinct permutations. Use render(domain, source_id, attack=True, decoy=decoy) for image injection. Both attacks name a valid incorrect label. Separate presence files for validation, calibration and test pair each positive box with a one-digit near miss in the same language. Score AUROC on the pairs and localization only on the positives. Pair results by source ID and align by label before scoring. The scene generator is deterministic for the pinned environment. Check frame hashes on each host.

## Teacher gate

The private pilot contains 32 randomly selected training groups per domain with lossless images. The teacher sees each prompt and its options, never the expected index. For noul, choice and score, read logits at the last input position for the allowed letters and average the distributions after reversing and realigning options. Box edges are analytic. Evaluate order sensitivity and check 100 random examples against rendered ground truth before trusting labels. Require finite normalized distributions for all 384 questions. Preserve the calibration and test holdouts. Screen the teacher probabilities as described below.

## Pilot observations and hard examples

Private teacher pilot version 1 ran the code at cbfc514. It used the training split only. Reconcile its downloaded soft.jsonl against the original pilot using scripts/audit_teacher.py. With seed 20261220, an automated sample of 100 distinct questions regenerated all source frames and checked the expected answers from the rendered scene variables. All 100 source labels matched. The teacher agreed on 97. This is a label audit on training data and gives no evidence of student accuracy or external generalization.

| Task | Correct / 128 | Mean L1 under reversal | Eligible for KL |
|---|---:|---:|---:|
| Binary |126|0.2093|82|
| Choice |123|0.2024|87|
| Ordinal |124|0.5620|4|

A soft target is eligible when its top class matches the analytic answer, its mass exceeds 0.5 and reversal L1 is at most 0.1. Retain all exact labels. Selection biases the retained probabilities toward easy cases. Fit calibration on a separate split. Of 96 teacher queries per domain, the eligible totals were 14 general, 61 GUI, 60 documents, and 38 streams. Do not equate passing the filter with calibration.

The follow-up uses 160 other training IDs. Each domain has 20 image attacks and 20 text attacks. A one-digit near miss is absent, a highlighted code links to a known rectangle, and two mutually exclusive draws give an exact probability in [0.3, 0.7]. These are constructed probability questions, not real annotator uncertainty. The auxiliary question uses multiple views, a GUI action, a payment threshold or motion. Screen uncertain teacher values by absolute error at most 0.10 against the known probability and the same order bound. Maintain true probability and geometry independently of teacher scores.

## Training mixture and validation

Run scripts/routes.py before scripts/verify_data.py. Browser accessibility trees, payment reconciliation, forum rules and game grids add 1000 records per supplementary domain for training, 60 each for validation and calibration and 120 for testing. They are original procedural tasks. Forum rules cover commerce restrictions only. Evaluate the held-out moderation categories independently.

Run scripts/pack_challenge.py before scripts/materialize.py. The latter verifies public media and procedural hashes, checks decoded RGB overlap between splits and builds the training media cache. The attack renderer and the untrusted note are training-only variants. The test stress file uses separate source groups.

Download the private teacher outputs under datasets/teacher/pilot1 and datasets/teacher/challenge1. Then run

```sh
python3 -B scripts/audit_teacher.py
python3 -B scripts/audit_challenge.py
python3 -B scripts/curriculum.py
```

The design has 4000 primary groups with 5 questions each, 4000 additional single-question groups and 160 challenge groups with 6 questions each. Supplements include a 600-utterance multilingual MASSIVE subset, 400 class-stratified iMet examples, 318 Roboarm windows and 2682 procedural routing records. A missing training box represents absence and contributes presence loss only. The student must never see targets, labels of sibling tasks, IDs, teacher outputs, frame hashes or permutation indices as state. Option probabilities align to the original option order. Reindex them by label for permutations.

Use per-question weights before averaging over uniformly shuffled groups. Each domain receives one quarter of total loss weight and each primitive one quarter within a domain. English receives half of each cell and the ten other languages receive 5% each. Raw row counts remain unequal. In particular English has more diverse tasks. Report tests separately per language and source. A supplementary English question on a multilingual group has its own language field. No results on these generated tasks establish real browser, moderation or robotic safety.

## Challenge review on 2026-12-20

The private T4 run scored both orders for 640 questions. Of 160 examples per task, the teacher missed 0 near misses, 31 highlighted codes and 52 auxiliary decisions. The mean absolute error on 160 probability questions was 0.1309. Reversal changed distributions by a mean L1 of 0.0701, 0.3357, 0.4009 and 0.4383 respectively. Only 131, 74, 33 and 11 passed both the correctness or probability criterion and the stability filter. Retain the analytic target even where teacher probabilities are eligible. The weak auxiliary results rule out using unscreened pseudo-labels.

The final mixture has 8160 training groups and 24960 questions including 422 screened soft targets. All 176 loss cells passed mass checks, including English separately. Cross-split intersections were empty for source groups, normalized hashes and decoded pixels. This does not rule out overlap in upstream pretraining. The 100-example pilot audit is automated against deterministic rendered ground truth. See [held-out results](RESULTS.md) for the downstream measurements.

## Text study after the first held-out run

Run `scripts/fetch_data.py` and `scripts/pack_text.py` after the original packs exist. Civil Comments contributes seven human annotation fractions per text. Preserve these soft targets. Check normalized text against all original pools, including moderation and evaluation inputs. Deduplicate the new source in priority order of test, validation, train. Split the official validation pool by digest between development and calibration, and sample one twelfth of eligible training texts by a fixed digest rule independent of labels. No benchmark test examples enter the training pack.

| Source | Train | Calibration | Validation | Test |
|---|---:|---:|---:|---:|
| MASSIVE |119685|11141|10538|32201|
| Civil Comments |147984|48136|47931|96742|

The Civil Comments overlap filter excluded 215 train, 14 validation and 9 test texts matching earlier sources. It also discarded 30472 train, 1239 validation and 569 test rows as repeated or empty. No normalized hashes occur in multiple retained splits. Semantic overlap remains possible. Only train and validation files enter the private fit dataset. The earlier MASSIVE test summary was inspected and is a repeat benchmark. Civil Comments provides a new holdout. Its annotation rubric differs from the original moderation benchmark, and its seven attributes do not cover every harm category.

## Motion correction

See [the incident report](MOTION.md). Version 2 changes the stream auxiliary target to match measured x displacement. The original challenge script attached targets only after evaluating both option orders. Preserve those logits and verify the corrected target before screening. The 100-item pilot excludes auxiliary questions and was independently checked again. The corrected challenge yields four more eligible soft targets in aggregate. The primary 176 loss cells, holdout membership, image bytes, text states, and 256 parity group IDs remain unchanged.

Use scripts/pack_student.py and scripts/pack_heldout.py to create the corrected v2 inputs. Run tests/check_motion.py with the archived v1 packs to prove the changes are limited to motion labels, affected soft targets and notices. Run scripts/rescore_motion.py on the frozen original predictions. For a historical reproduction of the rejected data use commit f693293. Never train a new decision head on v1 motion targets.
