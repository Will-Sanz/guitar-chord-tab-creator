# Pretrained3D hand-output availability — gate failed

**No classifier was trained.** This was a training-only component probe, not a new chord-accuracy experiment. The RTMPose-aligned crop yields only15/30 world-hand estimates, below the declared minimum6/10 for every class. Original fields yield17/30, so this fixed alignment does not improve availability. The ordinary2D joint graph remains the stronger usable representation.

## Protocol and input selection

Select30 original-view TRAINING tutorial fields,10 per C/G/D and one per distinct held shape, round-robin across all four training instructors. These30 holds are still correlated within their original sources. No photo validation, new143-frame world prediction or reserve was opened. Every selected input remains counted. Existing input/model/code hashes and the private per-field estimates/missing reasons are preserved.

Compare native224px fields with a fixed1.5x square crop around RTMPose's21 joints, rotated so wrist→middle MCP points upward and resized448px. MediaPipe uses stateless IMAGE mode, one hand and default.5 thresholds. Crop choice never uses the chord label. World features would encode2103D joint distances plus10 bends normalized by palm length; finiteness is not evidence of physical accuracy.

| Training chord | Fields / held shapes | RTMPose output | Native world output | Aligned world output |
|---|---:|---:|---:|---:|
| C | 10 | 10 | 6 | 5 |
| G | 10 | 10 | 5 | 5 |
| D | 10 | 10 | 6 | 5 |

Aligned outputs cover all four training source groups, but only5/10 examples of each chord. The gate requires at least6/10 for EACH class plus at least three sources. It therefore fails on every class; no biased classifier was fitted on the surviving half. The native control also misses13/30. RTMPose returns estimates for all30, suggesting the Task pipeline's additional palm/presence stage warrants a separate diagnostic; it does not prove which stage is at fault.

## Limits, verification and timing

World coordinates are pretrained model estimates, not verified3D joints, pressure/contact labels or string/fret assignments. Availability is not hand-detection or pose accuracy. There is no C/G/D classification accuracy, learned checkpoint, promotion or live-camera result from this probe. The2.38-second total includes both controls and initialization-dependent work; it is not a warmed-up per-decision benchmark.

Three geometry tests pass:3D similarity/reflection invariance with z retained, crop orientation/point retention, and distinct training-hold/source sampling. The existing official task bundle SHA256 is fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1. Code and prepared-input hashes are in coverage.json; detailed world outputs and source identities stay under ignored scratch. No dependency or original-environment change, GUI/camera, new user data or reserve access occurred.

The task logs include normal feedback-tensor and normalized-rectangle warnings; they are retained rather than suppressed. Neither warning is claimed to explain missing detections. Original4D/contact, GuiFiR, graph and affine results are preserved.

## Next bounded diagnostic

Run the existing task bundle's landmark network directly on the same RTMPose-supplied fields, with its presence score reported separately, to distinguish an upstream palm-detection failure from a downstream landmark-presence failure. This is a new protocol, not a relaxation of this failed gate. Do not treat an always-returned coordinate array as verified hand presence. A gated and an explicit RTMPose-accepted finite-feature condition must remain distinct; any eventual classifier must be evaluated on complete fixed sets without hiding misses.

[Pre-fit protocol](PROTOCOL.md),[all aggregate outcomes and hashes](coverage.json),[official output documentation](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Python). The report records a failed component test with no model fitting. Public joint-model and photo-source restrictions from earlier experiments remain applicable.
