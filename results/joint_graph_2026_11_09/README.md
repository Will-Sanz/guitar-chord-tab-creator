# Joint-distance and finger-bend classifiers — completed

**A predeclared linear control passes the safeguarded C/G/D gate; the four-way primary fails.** The safeguarded linear combination adds one correct C in each comparison set without losing G/D. A standalone three-way nonlinear model reaches25/30 tutorial holds and35/40 Will frames, preserving or improving every G/D count against RGB. C is still only5/10 tutorial holds, and HF C regresses8/14 versus12/14. No default is replaced and no fresh blind evaluation is claimed.

## What changed

The model receives210 pairwise distances among21 estimated joints plus10 finger bends, normalized by palm length. It uses no RGB embeddings, source identity, line descriptors or guessed absolute fret numbering. The frozen public RTMDet/RTMPose networks still use image pixels to locate joints. This is supported open C/G/D shape recognition from estimated finger positions, not physical contact reconstruction or exact tablature. It cannot identify fret transposition from hand shape alone.

The three predeclared models isolate a linear ridge head, a Gaussian kernel head, and a four-way Gaussian kernel head with other-chord negatives. The four-way model was declared primary before fitting; the linear control was not selected after the fact and its passing result is reported as a secondary finding. All three were frozen before any new footage score.

## Data and failures

Use1,058 existing original-view TA fields plus155 labeled Albert C/G/D photos for all variants; four-way additionally uses313 named other-chord photos. There are1,526 native candidate fields,1,469 with usable estimated joints (C454/G376/D341/other298). All58 validation fields have estimates. Exact-pixel checks find no train/validation overlaps, same-label training duplicates or contradictory inputs. Person and near-duplicate independence across public sources remains unresolved; original tutorial frames and scene variants are correlated.

Forty-two photos with missing chord labels are excluded, not called unknown. The first preparation stopped on a supplemental-pack path; the second was stopped on the missing-label audit before encoding. Neither produced a cache or trained model. The final corrected run alone supplied features. Logs are retained locally, protocol amendments and source hashes publicly. No new user data, reserve evaluation or original-environment modification was used.

## Validation-only choices

Four training instructors provide held-instructor CV with all sibling frames kept together. Group/class/source weights and normalization use only training rows. Missing frames contribute unknown probability when averaging holds. Kernel gamma.25/1/4 and ridge regularization.01/.1/1 are fixed grids; the linear control uses the same regularization values. No seeds or thresholds were retuned from footage. Fitting all candidates and refits took2.46seconds on frozen coordinates; this excludes joint extraction.

| Variant | Selected gamma / regularization | CV C/G/D correct (17 each) | Raw photo C/G/D (6/9/9) | Other-chord rejection /34 | C-rescue threshold |
|---|---|---|---|---:|---:|
| linear3 | 0.0 / 1.0 | 15/13/17 | 5/9/9 | 0 | 0.6 |
| rbf3 | 0.25 / 0.01 | 17/15/17 | 5/9/9 | 1 | 0.8 |
| rbf4 | 1.0 / 0.1 | 17/13/17 | 5/8/8 | 17 | 0.6 |

Each selected correction improves photo-validation C5/6→6/6 while preserving every correct RGB G/D example. The positive-part-normalized ridge outputs are uncalibrated scores. A higher CV score did not guarantee better footage transfer. The four-way model rejects other chords on photos but rejects too many supported poses on Will footage; availability remains40/40, so this is a classifier failure, not missing hand detection.

## Frozen footage comparisons

All counts include missing observations. Tutorial results average two frame probabilities per hold; Will and HF are frame/image counts. Baseline C/G/D: tutorial1/9/10 out of10each; Will0/11/14 out of13/13/14; HF12/7/11 out of14/14/15. Current RGB baseline reproduces exactly.

| Variant | Set / unit | Raw C/G/D | Safeguarded C/G/D | Raw unknown outputs |
|---|---|---|---|---:|
| linear3 | Tutorial30 holds | 5/10/10 | 2/9/10 | 0 |
| linear3 | Will40 frames | 5/13/14 | 1/11/14 | 0 |
| linear3 | HF43 photos | 6/13/11 | 13/7/11 | 10 |
| rbf3 | Tutorial30 holds | 5/10/10 | 1/9/10 | 0 |
| rbf3 | Will40 frames | 9/12/14 | 2/11/14 | 1 |
| rbf3 | HF43 photos | 8/12/11 | 13/7/11 | 10 |
| rbf4 | Tutorial30 holds | 3/10/10 | 1/9/10 | 2 |
| rbf4 | Will40 frames | 0/0/3 | 0/11/14 | 36 |
| rbf4 | HF43 photos | 6/12/10 | 13/7/11 | 13 |

Hand estimates are available on60/60 tutorial frames,40/40 Will frames and33/43 HF frames for every variant. The ten missing HF observations remain errors/unknown in the raw path and fall back to RGB in the combination. Finite joints are not independently verified contacts.

The standalone linear and three-way nonlinear models both retain all baseline G/D counts across the three partitions. The nonlinear model improves Will C5/13→9/13 relative to the linear model on identical features/data, but loses one G relative to that stronger linear result (13→12; still above RGB11). Both get tutorial C5/10. The safe linear path passes the declared gate (tutorial C2/10,Will1/13,HF13/14, all G/D unchanged); the safe nonlinear path does not improve tutorial C and fails that gate. The four-way primary fails raw G/D and the safe C gate. These are limited development gains, not a reliable general solution.

## Speed

Measured sequentially on the same ten fields,100 calls per mode after10 warmups, CPU Torch4/OpenCV2/ORT2 threads. Raw includes detector,21 joints,graph and classifier; combined adds the RGB reference and C correction.

| Variant | Raw median / p95 | Combined median / p95 |
|---|---:|---:|
| linear3 | 35.4 / 37.2ms | 67.1 / 70.7ms |
| rbf3 | 35.4 / 37.2ms | 66.8 / 70.1ms |
| rbf4 | 36.5 / 38.6ms | 67.8 / 89.3ms |

The initial primary-only measurement is retained separately:35.4/37.4ms raw,67.1/71.7ms combined; RGB31.1/34.0ms. The all-variant primary repeat has a higher p95, and is reported rather than discarded. Single-run host load varies. Capture, field setup, smoothing and actual chord-change response are excluded; no hardware camera trial was run.

## Verification and next experiment

App suite:126 tests,20 optional skips. Six new graph/source-eligibility tests pass in both app and isolated training environments. Independent standard-library recount checks all CV matrices/selection, validation decisions,143 frame predictions per variant,30 hold averages, G/D flags, baseline reproduction and frozen code/model hashes. All25,221 original assignment files and critical hashes remain unchanged. The recheck requires the two locally restored ONNX assets because their hashes are part of this experiment's freeze; source URLs/hashes are in the earlier GuiFiR asset manifest.

The next controlled test will canonicalize the projected hand using a palm-relative affine basis. Euclidean distances ignore translation/rotation/scale but still change under foreshortening; the remaining C errors motivate testing this view dependence. Affine normalization is only an approximation for a nonplanar3D hand, so degenerate palms must become unknown and all failures stay in the denominator. Keep the same data, classifiers, grids, validation selection and no-post-footage tuning. No larger image encoder or new user recording is required.

## Reproduction and source restrictions

From the repository root in the existing isolated Torch/NumPy/OpenCV/ONNX Runtime environment, run `joint_graph_experiment.py prepare`, then `fit`; freeze all models/code/selection/ONNX hashes before `score`. Existing outputs refuse overwrite. `recheck.py` independently recounts saved evidence with the standard library plus the restored local asset bytes. `benchmark_variants.py` times all fixed models without retraining. Private native inputs, source metadata and caches remain under ignored scratch paths. Derived states and public aggregate/prediction evidence are retained here. Public photographs are research inputs with unresolved image-license mapping; do not rehost the raw images or annotation CSVs. Attribute [RTMPose/OpenMMLab](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) and the existing Albert/Keck/HF data sources linked in earlier reports. Source code licensing does not relicense datasets.

See [fixed protocol](PROTOCOL.md), [data audit](data_audit.json), [preparation failures/provenance](preparation_provenance.json), [all selections](selection.json), [freeze](evaluation_freeze.json), [every prediction](reused_predictions.json), [hold decisions](tutorial_hold_predictions.json), [all-variant timing](latency_all_variants.json), [independent recheck](recheck.py) and [assignment guard](assignment_preservation.json). Preserve the current app default; this is an opt-in research candidate, not verified physical string/fret contact recognition.
