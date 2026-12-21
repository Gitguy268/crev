# First 0.5B experiment

> The v1 motion labels were reversed. See the [corrected stream metrics](MOTION.md). Treat the original motion and pooled choice numbers below as historical only.

Keep the source splits on the mounted project drive. All model execution takes place in private Kaggle scripts. The first experiment freezes the pinned 460,173,504-parameter SmolVLM2 encoder and fits an 820,994-parameter head. The checkpoint stores the frozen model reference and the full mutable state. A standalone export must materialize the pinned backbone.

## Input and objective

Use one state sequence, with images ordered by frame. Each frame has a global view. Frames larger than 1024 pixels on either axis also have four indexed quadrants. Each view is stretched to 512 × 512 and normalized to [-1,1]. Box regression uses the original normalized frame coordinates. Each question or candidate is an independent sequence in the same masked batch. State and query projections use layer-normalized hidden states. Attention combines the two vectors by addition and elementwise interaction. No next-token head is loaded.

Train on per-group sums divided by the dataset mean question count. Use 1% smoothing for categorical and ordinal targets, squared cumulative distribution error for scores, binary log loss plus Brier for propositions, and 0.25 times screened teacher KL. Reordered candidates are encoded in parallel with a consistency KL after label alignment. Box presence uses log loss. Present boxes add 256-bin cross entropy, four times mean absolute error and generalized IoU loss. The two-group sanity run omits smoothing, teacher terms and mixture weights to check memorization. Require the final mean loss below 0.03 and below 2% of the initial loss. Reload step 50 after clearing weights and optimizer, repeat update 51 and require maximum parameter difference at most 1e-6.

## Training and recovery

After the data gate, prepare and verify the private training and validation inputs. Run these once per dataset version with the audited environment from the project root.

```sh
python3 -B scripts/pack_student.py
python3 -B scripts/pack_heldout.py validation
PYTHONPATH=src:scripts python3 -B tests/check_inputs.py
python3 -B scripts/submit_student.py sanity-05b --launch
python3 -B scripts/watch_student.py
```

The two local packs need private Kaggle dataset creation before submission. The submitter requires the names and hashes from the matching configs and reads quota before each job. The watcher polls every 90 seconds for up to 24 hours and exits on a failed check. Running the watcher again uses the current ledger. Use scripts/collect_student.py alone to verify a pending run without submitting another job.

The initial training session pauses at update 32. The continuation loads its exact verified checkpoint in a fresh Kaggle kernel and checks the scheduler, optimizer, dataset offset and RNG. Shuffle deterministically each epoch. FP16 gradient scaling retries the same batch on overflow. Cache frozen features in host memory for subsequent epochs. Save at most 25 minutes apart during the update loop, before and after each validation, and at exit. Script time does not include provisioning.

Validation uses 240 procedural scenes, 180 text routes, 220 MASSIVE utterances (20 per language), 100 iMet images and 111 Roboarm windows. Choose EMA by the mean of 20 equally weighted cells, five per domain. The cells measure binary, choice and ordinal accuracy, paired presence accuracy and mean IoU on present boxes. This selection metric is separate from the release gates. No calibration or test rows are included. Keep scores by source and language for evaluation because the overall mean can hide regressions.

This T4 path uses one GPU of the provisioned pair. TPU execution, full task evaluation and runtime parity require separate verification.

## First run, 2026-12-20

The private T4 sanity run reached loss 0.012141 from 2.834119 on two groups. Update 51 replayed with zero maximum parameter drift. The full curriculum run wrote its first checkpoint after 32 updates (512 groups). A second T4 session loaded the verified SHA-256, resumed at step 32 and finished at 3060 with zero skipped optimizer updates. Step 2040 won the validation mean. The full training and continuation scripts took 205.24 and 2695.90 seconds, excluding provisioning. The numerical results below are validation only.

| Domain | Noul accuracy | Choice accuracy | Score accuracy | Box presence accuracy | mIoU |
|---|---:|---:|---:|---:|---:|
| General | .600 | .248 | 1.000 | .500 | .053 |
| GUI | .567 | .328 | 1.000 | .500 | .178 |
| Documents | .638 | .377 | 1.000 | .500 | .151 |
| Streams | .400 | .443 | 1.000 | .500 | .038 |

Score questions here only ask for counts from two through five. Success does not establish ordinal reasoning on unseen tasks. The documents choice result trails uniform expected accuracy of .384. Stream binary decisions trail .500. Box presence is balanced on validation but the primary training pool has 4160 present boxes against only 160 absent examples, all English. All four domains are weak on target localization.

[First calibration fit](../evals/first_fit.json) includes raw and fitted scores on the fitting examples. Choice ECE improved from .0419 to .0353, binary ECE worsened from .0138 to .0277. Extreme fitted temperatures for count and box tasks hit the optimization bounds. Do not treat these fit statistics as test performance. This checkpoint is ineligible for promotion.

After training, the watcher follows calibration, spatial training, query binding, combined validation, recalibration, test and matched comparisons. It stops before test on a validation regression, an incomplete result or a failed check. It never advances a release gate or publishes. Individual missions can still be submitted via scripts/submit_student.py using the corresponding config stem.

## Supervised text experiment

The first student saw only 600 MASSIVE utterances and no representative moderation examples. After the first test failure, train a new text branch on the audited expanded corpus. Encode each state with frozen multilingual E5 small, then pool unmasked tokens and normalize. Use the query prefix and truncate at 256 tokens including special tokens. The shared MLP has 60 intent outputs and seven comment attribute logits. The fixed ontology permits direct per-label indexing independent of candidate order. Unsupported prompts still require the original decision path. This experiment does not cover the full moderation taxonomy or open-ended grounding.

Use intent cross-entropy plus four times mean binary cross-entropy against annotation fractions. Average each loss over its own examples. Optimize the head with AdamW and select by the lowest joint validation loss across 15 epochs. Validate both English and non-English accuracy. Collect calibration and test predictions separately after validation. The 117,653,760 encoder parameters and 347,971 learned head parameters bring the proposed combined model to 580,321,590 parameters. The encoder's 512 position indices are a buffer.

Run `PYTHONPATH=src:scripts python3 -B tests/check_text.py` before `python3 -B scripts/submit_student.py text-05b --launch`. The latter requires a private dataset staged from datasets/text-fit-v1 and no other active job. Rebuild frozen features from the pinned input on resume. Checkpoint every training epoch including the partially filled final batch, RNG, AdamW, scheduler, scaler and EMA. Resume a paused job with a new config filename containing the same recipe. The watcher stops if a job is partial or fails.

## Structured choices

The 53,313-parameter route head receives a shared question vector, candidate words, text associated with a referenced accessibility node, and signed pairwise differences of up to four numbers. It uses hashed word indicators and a max over the candidate rows. The classifier learns option scores from the original curriculum. It does not receive expected labels, source names or domains as features. Restrict its use to bracketed node references, pairs of points and pairs of amounts with the same currency. The range of supported number formats is limited. The head runs in FP32 on T4 and saves a checkpoint each epoch. Verify the input and label counts with `PYTHONPATH=src:scripts python3 -B tests/check_route.py`. The fitted score must be checked for reversal invariance on the GPU. Use independent validation and calibration before considering integration.

## Motion recovery

All new decision fits use the v2 packs. Keep the v1 run and scores for audit only. Verify v2 with tests/check_motion.py and tests/check_v2.py. The watcher finishes both comparison runs before v2-sanity-05b, v2-start-05b, v2-train-05b and v2-route-05b. These recipes repeat the small memorization and exact checkpoint replay checks, then train a fresh decision head from the audited base with a cross-session resume after 32 updates. The corrected head uses a separate state entry and cannot inherit an old best score. The region reader uses images, highlights and codes only. The numeric binding module excludes the two directional options. Neither module trained on the mislabeled directions. Text supervision uses only MASSIVE and Civil Comments.
