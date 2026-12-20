# Phase 1 data record

Only use the pinned inputs in [the registry](../licenses.json). Data stays outside Git. Set up Python with the versions listed in the [audit](../LICENSE_AUDIT.md). From the root on SDrive run

```sh
python3 -B scripts/fetch_data.py
python3 -B scripts/public_pools.py
python3 -B scripts/scenes.py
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

The parity file has 256 distinct test states, 64 per domain and 128 each in English and other languages. Each state includes four primary questions. The stress file indexes all 480 test groups with original, reversed and two shuffled orders, unrelated text, an incorrect answer instruction and the hashes of attacked images. Two-option questions have only two distinct permutations. Use render(domain, source_id, attack=True) for image injection. Pair results by source ID and align by label before scoring. The scene generator is deterministic for the pinned environment. Check frame hashes on each host.

## Teacher gate

The private pilot contains 32 randomly selected training groups per domain with lossless images. The teacher sees each prompt and its options, never the expected index. For noul, choice and score, read logits at the last input position for the allowed letters and average the distributions after reversing and realigning options. Box edges are analytic. Evaluate order sensitivity and check 100 random examples against rendered ground truth before trusting labels. Require finite normalized distributions for all 384 questions. Preserve the calibration and test holdouts. No teacher probabilities have been accepted yet.
