# Motion label correction

In the original stream scenes a negative horizontal displacement was labeled right and a positive displacement was labeled left. All 1,240 primary scene groups and 40 training variants were affected. The corrected generator uses the change in the rectangle position. The verifier locates the blue pixels in all three frames independently. The v2 packs preserve the original images, split membership, options and questions.

The original training run used 1,040 reversed targets. It is disqualified. These are diagnostic rescored results from immutable prediction shards with the original temperatures. They cannot validate a corrected training run. The two comparison models never trained on these labels. Their predictions remain usable after correcting the ground truth.

| Run | Split | Motion items | Original motion accuracy | Corrected motion accuracy | Corrected stream choice accuracy |
|---|---|---:|---:|---:|---:|
| joined_validation | validation | 60 | 66.67% | 33.33% | 51.20% |
| joined_calibration | calibration | 60 | 60.00% | 40.00% | 56.45% |
| joined_test | test | 120 | 54.17% | 45.83% | 56.50% |
| 0.8B | test | 120 | 57.50% | 42.50% | 56.50% |
| 2B | test | 120 | 48.33% | 51.67% | 65.72% |

[Detailed corrected metrics](../evals/motion_corrected.json) include stress and reorder results. The historical aggregates for choice, any affected domain and any pooled language metrics that include motion are superseded. Only motion labels were changed. Per-language MASSIVE, Civil Comments, text-only routing, numeric grounding and all non-choice metrics are unaffected.
