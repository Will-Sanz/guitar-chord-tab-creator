# augmented rbf3 — completed frozen comparison

This predeclared PRIMARY fails the declared safeguarded development gate. Raw G/D preserved across the three fixed comparison groups: **True**. Safeguarded G/D preserved: **True**. Tutorial C improves after safeguarding: **False**. App/default unchanged. A passing small correction is development evidence, not a solved recognizer.

## Question, representation and data

Does adding3D finger shape improve the stronger2D semantic model? Concatenate220 RTMPose2D distances/bends,220 gated3D distances/bends and an explicit world-availability bit. If world output fails, its feature block is zero with flag0 while the original2D block remains. If RTMPose fails, the whole observation is unavailable. This is missing-feature handling, not invented3D joints.

Pixels localize joints, while the chord head receives only joint relationships. There is no RGB embedding, source identity, guessed fret origin, verified pressure or physical finger/string/fret-contact supervision. The two prior component probes remain separate: Task aligned15/30 failed; direct landmark30/30 passed. Availability and pretrained presence are not ground-truth pose accuracy.

Training keeps all1,526 native fields: C466/G385/D362/other313. These comprise1,058 original TA fields plus155 Albert C/G/D and313 named other-chord photos;42 missing labels are excluded. Three-way heads omit the313 negatives; rbf4 includes them. This head fits3307 usable eligible rows. Family-wide usable fields:1469; usable class counts:{'C': 454, 'D': 341, 'G': 376, 'unknown': 298}. Gated world counts:{'C': 417, 'D': 264, 'G': 358, 'unknown': 291}. Validation has58 fields, family usable58, world available55. Exact native pixel/label/group/RGB-control checks reproduce the previous experiment; no exact overlaps or duplicate conflicts were found. Unresolved public-person and near-duplicate overlap still limits claims.

### New controlled change:training geometry augmentation

The descriptor remains441D at inference. Two fixed mild view distortions are added only to available public-photo TRAINING geometry; no tutorial/validation/evaluation augmentation. The native1,526 fields generate2730 extra views and4256 total feature observations (4199 usable). They are not new independent images. World distances/availability remain unchanged. Two inconsistent distance reconstructions receive no extra views;57 original misses remain and102 tutorial frames are unchanged. Class/source/capture weights split among views. Family-wide usable fields above refers to native fields, not augmented observations.

## Training and pre-comparison selection

Class/corpus/capture-group balanced ridge or Gaussian kernel ridge uses training-only mean/std, floor.05 and clip±12. Scores are positive-part-normalized ridge outputs, not calibrated confidence. Four tutorial training instructors define held-instructor folds; the102 frames average into51 held shapes. G>=9/17,D>=13/17 is the CV floor, then rank C,F1,stronger regularization,smaller gamma. Photos remain training data in each fold; this is not proof of new-person photo generalization. Every candidate is retained below.


|Gamma|Regularization|CV C/G/D out of17 each|Macro F1|G/D guard|Chosen|
|---|---|---|---|---|---|
|0.25|0.01|16/14/17|0.9213|True|False|
|0.25|0.1|17/13/17|0.9190|True|False|
|0.25|1.0|17/14/17|0.9397|True|False|
|1.0|0.01|17/14/17|0.9407|True|False|
|1.0|0.1|17/14/17|0.9407|True|False|
|1.0|1.0|17/14/17|0.9407|True|True|
|4.0|0.01|17/14/17|0.9407|True|False|
|4.0|0.1|17/14/17|0.9407|True|False|
|4.0|1.0|17/14/17|0.9407|True|False|

A separate C-only safeguard uses the old58-photo validation set and fixed RGB reference. It preserves every previously correct G/D observation, then maximizes C gain,fewer overrides,higher threshold. If no positive gain exists,1.01 disables it. This threshold is frozen before footage scoring. Standalone results remain visible.


|C threshold|Correct G/D preserved|C gain|Overrides|Validation C/G/D|
|---|---|---|---|---|
|0.4|True|1|11|6/2/8|
|0.5|True|1|10|6/2/8|
|0.6|True|1|9|6/2/8|
|0.7|True|1|4|6/2/8|
|0.8|True|0|2|5/2/8|
|0.9|True|0|1|5/2/8|
|0.95|True|0|0|5/2/8|
|0.99|True|0|0|5/2/8|
|1.01|True|0|0|5/2/8|

Selected threshold **0.7**; validation C gain **1**. Raw validation C/G/D=5/8/9 out of6/9/9; other-chord rejection=1/34.

## Fixed exposed comparison — complete denominators

All new heads and thresholds in this follow-up were frozen together before any new follow-up143-frame prediction. Tutorial60 frames average into30 two-frame holds (10/chord); Will40 frames (C13/G13/D14); HF43 photos (C14/G14/D15). These sets were exposed in previous experiments and guide development. They are not fresh blind-player tests, and frames within a recording are correlated. Each model is scored once with no retuning.


|Comparison|Path|Correct C/G/D|
|---|---|---|
|Tutorial30 holds|Fixed RGB|1/9/10|
|Tutorial30 holds|Prior2D rbf3|5/10/10|
|Tutorial30 holds|New raw joints|5/10/10|
|Tutorial30 holds|New safeguarded|1/9/10|
|Will40 frames|Fixed RGB|0/11/14|
|Will40 frames|Prior2D rbf3|9/12/14|
|Will40 frames|New raw joints|9/12/14|
|Will40 frames|New safeguarded|0/11/14|
|HF43 photos|Fixed RGB|12/7/11|
|HF43 photos|Prior2D rbf3|8/12/11|
|HF43 photos|New raw joints|9/13/11|
|HF43 photos|New safeguarded|13/7/11|


|Partition|Native frames|Usable frames|Raw frame C/G/D|Raw unknown calls|
|---|---|---|---|---|
|external|60|60|10/20/20|0|
|hf_test|43|33|9/13/11|10|
|secondary|40|40|9/12/14|1|

## Raw confusion matrices

Rows are true C/G/D/unknown; columns predicted C/G/D/unknown. Tutorial uses independent held-shape averages; the other two use original frames. Every miss and unavailable observation remains.

### Tutorial held shapes

|True chord|Pred C|Pred G|Pred D|Pred unknown|
|---|---|---|---|---|
|C|5|5|0|0|
|G|0|10|0|0|
|D|0|0|10|0|
|unknown|0|0|0|0|

### Will frames

|True chord|Pred C|Pred G|Pred D|Pred unknown|
|---|---|---|---|---|
|C|9|0|3|1|
|G|1|12|0|0|
|D|0|0|14|0|
|unknown|0|0|0|0|

### HF photos

|True chord|Pred C|Pred G|Pred D|Pred unknown|
|---|---|---|---|---|
|C|9|0|0|5|
|G|0|13|0|1|
|D|0|0|11|4|
|unknown|0|0|0|0|

## Speed, reproducibility and interpretation


|Measured CPU path|Median ms|p95 ms|
|---|---|---|
|raw|42.83|45.09|
|combined|75.01|80.82|

Each path uses the same10 available fields,10warmups,100 sequential calls; Torch4,OpenCV2,ORT2 andLiteRT2 threads. Raw includes localization,2D joints,aligned landmark network,feature construction and chord head. Combined adds RGB reference and C safeguard. World-only still needs RTMPose to supply its crop. Startup,camera,capture,calibration,smoothing and actual chord-transition response are excluded. The inherited single-head latency.json times rbf4; latency_all_variants.json above is the applicable per-head benchmark. Neither establishes a live product demo.

The declared follow-up primary is augmented hybrid rbf3. All other heads remain controls regardless of their scores; there is no retrospective primary switch. Preserve each loss against RGB and the stronger prior2D head. A3D estimate can be uncertain or wrong even with high presence, especially hidden fingertips. Finger-to-string/fret contacts and open/muted strings still require board geometry/contact supervision. These models recognize shapes; they cannot honestly output verified physical contacts. Original frozen code,assignment,environments,reserves and app defaults remain unchanged.

Model SHA256:c18317d25dafa9f832d91c050e67b8611aa81e3e9c88833c9ce89c33931a3fca. Descriptor:hybrid441_mild_projected_training_views_v1. Feature cache SHA256:5949e263e4f2f905db1e2f78311a00b15d358994a32f99055fd37ef6245c9cb2. All states/thresholds and57 public source/algorithm files were pinned before scoring; four local model assets are pinned separately. Unwrapped fitted arrays remain private and exact equality was checked after descriptor metadata. A standard-library independent recount verifies every CV choice,threshold decision,143 predictions,30 hold averages,metrics,G/D flags,baseline controls and frozen file hashes. Aggregate source/runtime provenance is public; raw public-source images,metadata and per-source joint ledgers remain local. The preceding world/fusion checks passed in both environments; this follow-up adds two focused checks for descriptor transformations or column mapping. Augmentation full app snapshot:138 tests,20 optional skips. The finger-subset suite is checked separately before publication.

## Stronger follow-up acceptance against unaugmented hybrid

Raw path passes strictly higher tutorial C with no C/G/D loss anywhere:False. Safeguarded path passes that stronger test:False. A pass against the older RGB guard alone does not make this follow-up better than the leading hybrid.


|Comparison|Unaugmented hybrid raw C/G/D|New raw C/G/D|Unaugmented safeguarded C/G/D|New safeguarded C/G/D|
|---|---|---|---|---|
|external|5/10/10|5/10/10|5/9/10|1/9/10|
|secondary|12/13/14|9/12/14|12/11/14|0/11/14|
|hf_test|8/10/11|9/13/11|14/7/11|13/7/11|

## Preserved follow-up protocol

# Mild viewpoint augmentation of finger geometry — declared before fitting

The previous hybrid rbf3 improves Will C12/13 and preserves raw G/D against RGB, while its safeguarded path reaches tutorial C5/10,Will C12/13,HF C14/14 with all RGB G/D counts preserved. Tutorial C remains weak. Pure3D and hard palm-affine canonicalization fail G/D preservation. Keep those outcomes unchanged. Test the TA's augmentation recommendation with mild view changes to the inferred finger geometry, preserving complete2D/3D hand evidence.

Use the frozen hybrid441D cache. Keep all1,526 native training fields and every original missing observation. For each available NON-tutorial public-photo training field, reconstruct2D positions from its210 pairwise distances by classical rank-two MDS. Require nondegenerate rank and relative distance stress<=.001, fixed as in the earlier affine diagnostic. Generate two additional views using fixed matrices [[.85,.15],[0,1]] and [[1,0],[-.15,.85]] in that reconstructed coordinate basis. Recompute only the220D2D graph; retain the220D world graph and availability bit because rigid camera changes preserve3D distances. These are approximate projected view augmentations, not exact3D rendering or new independently labeled images. Translation and in-plane rotation already leave graph distances invariant, so duplicating those would add no geometry information. Do not search transformations from footage outcomes.

Do not augment tutorial rows: retain exactly102 frames/51holds for the unchanged held-instructor CV algorithm and no augmented validation-fold leakage. Public-photo rows retain original corpus/source/capture group/hold and labels; frame IDs get a view suffix. Group-balanced weights divide among the added views so capture groups gain no relative aggregate weight. Reject unstable reconstructions without removing their original observation. No augmentation of validation/evaluation, no new targets or contact labels. Report native fields and derived views separately; roughly4,000 feature observations do not mean4,000 independent photos. No raw public media or source identities are redistributed.

Reuse unchanged weighted linear3/rbf3/rbf4,CV grids/floors/selection,photo safeguard,metrics and runtime encoder. Predeclared primary: augmented hybrid rbf3. All three heads retained. Fit all before any new augmented143-frame comparison; freeze source/cache/model/selection/asset identities and score once without retuning. Standalone G/D preservation and safeguarded validation/tutorial-C/all-partition-GD gates remain. Compare also against unaugmented hybrid rbf3, including regressions on Will,HF and G/D. Stronger acceptance for this follow-up requires no lower C/G/D count than unaugmented hybrid on any comparison unit and strictly higher tutorial C; passing only the older RGB guard does not establish augmentation benefit.

Use explicit descriptor metadata, retain unwrapped arrays and verify equality, independent standard-library recount, all-variant sequential CPU median/p95 benchmark. Task-local runtime only; no original environment,assignment,default,reserve,existing frozen code or report changes. No live camera or physical-contact correctness claim. Save every outcome in a separate iteration tab before attempting further changes.
