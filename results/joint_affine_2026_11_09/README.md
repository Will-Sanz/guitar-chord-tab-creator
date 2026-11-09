# Palm-affine joint normalization — rejected

**None of the three normalized models passes the C/G/D guard.** The validation-selected corrections are disabled before footage scoring, so every safeguarded path simply reproduces RGB. Raw affine linear C rises to6/10 tutorial holds, but D falls to7/10. Raw affine nonlinear Will C reaches13/13 while G collapses to0/13. Perfect C alongside lost G is a rejected result, not success. Keep the previous unwhitened finger-relationship model.

## Controlled change and data

Keep the same1,526 native training fields, classes, source/capture groups,58 validation photos, pretrained joint weights, all three classifier families, candidate grids, training-fold selection and C safeguard. Only the coordinate descriptor changes. Reconstruct2D geometry from cached pair distances, form a wrist-relative basis from index-minus-little MCP and wrist-to-middle MCP, and compute the same210 distances plus10 bends in that basis. Runtime follows the identical distance-reconstruction path. There is no new image encoding, extra target, reserve use or user data.

The descriptor is mathematically invariant to nonsingular2D affine transforms, as verified by explicit shear/scale/reflection tests and direct-versus-reconstructed coordinate comparisons. This is a planar approximation for a3D hand, not contact recovery. Reject relative reconstruction stress above.001, insufficient rank or palm determinant ratio below.05; thresholds were fixed before fitting. Never omit rejected examples from counts.

## Availability and verification

Previously usable1,469 training fields become1,383:84 have an unstable palm basis and2 fail reconstruction consistency. The original57 unavailable fields remain unavailable. Validation drops58→54 because four palms are unstable. Tutorial evaluation has55/60 available frames, Will40/40, HF31/43. The previous descriptor had60/60,40/40,33/43. Rejected fields become unknown in the raw path and fall back to RGB in the safeguard.

The model states carry a descriptor ID; the dedicated loader rejects ordinary graph states and the ordinary loader rejects tagged affine states. Exact original fitted arrays and selection are retained locally before metadata wrapping. Numerical arrays are verified unchanged by serialization. Source, cache, groups, adapter and reused algorithms are hash-pinned before scoring. Public frozen hashes and two local ONNX identities are separated; runtime verifies assets against the frozen public asset manifest. The original graph source and states were not edited.

## Training and validation

Same class/corpus/group-balanced weighted ridge/kernel algorithms and four training-instructor folds. Same gamma.25/1/4, regularization.01/.1/1, same ranking and old58-photo validation. The four-way model remains the predeclared primary; three-way models are ablations. All candidate matrices and selected states remain in selection.json.

| Variant | CV C/G/D (17 each) | Raw validation C/G/D (6/9/9) | Other-chord rejection /34 | Safe C gain | Threshold |
|---|---|---|---:|---:|---:|
| linear3 | 12/13/16 | 4/9/8 | 3 | 0 | 1.01 |
| rbf3 | 16/14/16 | 4/8/8 | 6 | 0 | 1.01 |
| rbf4 | 16/12/14 | 3/8/8 | 22 | 0 | 1.01 |

All three safe C gains are zero, so correction is disabled at1.01. This decision precedes the new143-frame score. Do not lower thresholds or switch primary after seeing footage outcomes.

## Matched comparison with the preceding descriptor

Counts are correct C/G/D; tutorial denominators10/10/10,Will13/13/14,HF14/14/15. All missing/unknown observations remain. RGB baselines reproduce1/9/10,0/11/14,12/7/11 respectively. Safeguarded affine results equal those baselines for every variant.

| Model | Existing set / unit | Previous raw joint graph | Affine raw joint graph | Safeguarded affine |
|---|---|---|---|---|
| linear3 | Tutorial30 holds | 5/10/10 | 6/9/7 | 1/9/10 |
| linear3 | Will40 frames | 5/13/14 | 4/13/13 | 0/11/14 |
| linear3 | HF43 images | 6/13/11 | 7/10/10 | 12/7/11 |
| rbf3 | Tutorial30 holds | 5/10/10 | 4/8/7 | 1/9/10 |
| rbf3 | Will40 frames | 9/12/14 | 13/0/11 | 0/11/14 |
| rbf3 | HF43 images | 8/12/11 | 5/10/10 | 12/7/11 |
| rbf4 | Tutorial30 holds | 3/10/10 | 0/7/7 | 1/9/10 |
| rbf4 | Will40 frames | 0/0/3 | 3/0/13 | 0/11/14 |
| rbf4 | HF43 images | 6/12/10 | 6/12/9 | 12/7/11 |

All raw variants lose G or D relative to RGB in at least one partition, and also lose successes relative to their previous joint-graph counterparts. The nonlinear affine model's Will C13/13 is accompanied by G0/13 and D11/14, versus the previous C9/G12/D14. The representation change is rejected without post-score retuning. These are reused development inputs, not a new blind evaluation.

## Sequential CPU processing

| Variant | Raw median/p95 | Combined median/p95 |
|---|---:|---:|
| linear3 | 34.9/36.6ms | 66.4/72.3ms |
| rbf3 | 35.2/37.6ms | 66.5/70.3ms |
| rbf4 | 35.9/39.5ms | 66.6/70.4ms |

Same ten actual fields,100 calls per variant/mode after10 warmups; Torch4/OpenCV2/ORT2 CPU threads. Raw includes detector,joints,reconstruction,canonicalization and classifier; combined also includes RGB and disabled correction. Capture,setup,smoothing and actual chord-change response are excluded. Initial primary-only timing is retained separately; do not select a faster repeat as the result. Accuracy and coverage, rather than compute, prevent adoption.

## Interpretation and next test

Affine invariance did not improve cross-source chord recognition. It rejects some fields and changes information that may distinguish projected finger patterns; this run does not isolate representation loss from amplification of estimated-joint noise. It does not prove every geometric normalization fails. Preserve the stronger original220D graph and its successful safeguarded linear control.

Next, test whether a public pretrained estimator's3D hand-joint output can avoid the planar assumption. First measure training-only availability using a fixed RTMPose-aligned crop and default MediaPipe world-landmark thresholds; do not proceed as if those outputs were verified3D contacts. If coverage is inadequate, record the component failure rather than training a biased partial classifier. [Official MediaPipe output documentation](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python) describes separate image/world landmarks. Any3D predictions remain model estimates, not guitar string/fret or pressure ground truth. No new user data or dependencies are assumed.

## Reproduction and preservation

The adapter runs in a fresh CLI process and configures its own encoder/loader/paths while reusing the fixed old numerical code. Run `joint_affine_experiment.py prepare`,then `fit`; freeze before `score`; use `benchmark` for all variants. Existing outputs refuse overwrite. `recheck.py` uses the standard library to recount every public metric/selection/decision and public frozen-file hash. Runtime separately verifies local ONNX bytes against the pinned manifest. Raw images and source metadata stay local; derived states, aggregate results and prediction ledgers are retained. Respect the source research/attribution limits in the preceding graph report.

All129 app tests pass with20 optional skips; three new affine tests pass in the isolated training runtime, alongside the six preceding graph checks. The complete independent recount passes. No assignment, original environment, model default, demo, slide or reserve change was made. [Protocol](PROTOCOL.md),[data/availability audit](data_audit.json),[all CV/validation selections](selection.json),[freeze](evaluation_freeze.json),[all predictions](reused_predictions.json),[hold decisions](tutorial_hold_predictions.json),[timings](latency_all_variants.json),[recount](recheck.py) and the original model/code remain available. The midterm report must retain this negative result rather than report only the13/13 C number.
