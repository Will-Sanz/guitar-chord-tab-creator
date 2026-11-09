# Latest progress — November 9, 2026

Historical records are saved in tabs01–39. Tabs40–63 preserve21 additional fitted model variants,two component probes and one C-source audit. Every rejected model and failed preparation remains. This is a detailed working archive; tab00 provides the midterm-report draft and course requirements. It has not been submitted.

## Leading result:combined2D/3D finger relationships

The predeclared hybrid rbf3 receives estimated joint distances,finger bends and a3D-availability flag. Its chord head receives no RGB chord embedding or source identity. RTMPose localizes21 joints; a hash-pinned pretrained landmark network estimates3D shape from that supplied crop. A source-balanced nonlinear chord head is trained on the existing eligible data. This is a new trained classifier over pretrained joints,not fine-tuning of the pretrained hand network.

Raw finger-model counts: tutorial C5/10,G10/10,D10/10 (25/30 held shapes);Will C12/13,G13/13,D14/14 (39/40 frames);HF C8/14,G10/14,D11/15 (29/43 photos). All raw G/D counts meet or exceed the fixed RGB reference; raw HF C remains below RGB12/14. Relative to the prior2D rbf3,Will C rises9→12 and G12→13,tutorial counts are unchanged,and HF G falls12→10. Keep that tradeoff visible.

The separately frozen C safeguard combines this finger model with the RGB reference. C improves from RGB1/10→5/10 tutorial,0/13→12/13 Will,and12/14→14/14 HF. G/D stay9/10 and10/10 tutorial,11/13 and14/14 Will,7/14 and11/15 HF. This passes the declared development gate,including a positive old-photo-validation C gain and no lost correct validation G/D. The safeguard uses RGB; it is not a pure finger-only result. Unsupported other-chord rejection remains weak.

## Speed and usable checkpoint

The primary raw pipeline takes42.85ms median/45.00ms p95;the safeguarded path75.46/79.43ms on this CPU. Each uses10 fields,10warmups,100 sequential calls. These meet the one-second compute target,excluding camera,startup,calibration,smoothing and actual chord-change delay. No live-camera claim is made.

A standalone image prediction command is saved with the leading checkpoint. It reproduces a cached Will C prediction and its exact uncalibrated scores in both raw/protected modes. [Run the model](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_hybrid_2026_11_09/RUN_MODEL.md). App/demo defaults and prior models remain unchanged.

## What the other iterations taught us

- Plain2D joint relationships gave the first useful semantic result and a small safe correction.
- Hard palm-affine normalization loses G/D; all three corrections disable before scoring.
- The complete Task3D route fails availability15/30. Direct landmark inference on the identical supplied crops passes30/30 presence-qualified outputs; this does not verify true3D accuracy.
- Pure3D classifiers lose G/D. Keeping2D evidence alongside3D is essential in these comparisons.
- Mild view augmentation creates4,256 feature observations from1,526 native fields;it does not improve the leader and regresses Will C. These are not4,256 independent photos.
- Excluding thumb,or thumb plus little-finger relationships,does not improve the leader. All six working-finger controls are preserved.

## Remaining weakness and evidence limits

Tutorial C is still5/10. All five misses concentrate in one of two source groups;the other group is5/5. Overlapping fingertips,different projected grips and provisional per-hold source labels remain unresolved. No alternative label or cause is confirmed,and no benchmark labels or denominators were changed. Static audit and the source-label follow-up are in tab57.

These are exposed development comparisons with correlated frames/holds,not a new blind-player benchmark. The model recognizes supported hand shapes;physical finger-to-string/fret contact,absolute chord pitch under transposition,pressure,open/muted strings and tablature correctness remain unverified. Joint positions are estimates. The next scientific milestone is source-verified voicing/contact evidence and calibrated board-relative geometry,not a claim that the shape-only model solves arbitrary guitar transcription.

Independent recounts verify all21 new model selections/predictions,hold averages and frozen hashes. The latest app suite passes140 tests with20 optional skips;new geometry/interface checks pass in both app and isolated training environments. All25,221 assignment files/critical hashes are unchanged. Task-local dependencies,source/model/cache receipts and every outcome are preserved. Reserves,original environments and the original assignment are untouched;no new user data or approval is needed for this completed comparison batch.

[Leading model results](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_hybrid_2026_11_09/README.md),[all historical and new iteration records](https://github.com/Will-Sanz/guitar-chord-tab-creator/tree/main/report/midterm_history).

## Historical midterm report baseline follows
