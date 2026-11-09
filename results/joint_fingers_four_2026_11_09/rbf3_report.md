# fingers_four rbf3 — completed frozen comparison

This predeclared PRIMARY fails the declared safeguarded development gate. Raw G/D preserved across the three fixed comparison groups: **False**. Safeguarded G/D preserved: **True**. Tutorial C improves after safeguarding: **False**. App/default unchanged. A passing small correction is development evidence, not a solved recognizer.

## Question, representation and data

Does adding3D finger shape improve the stronger2D semantic model? Concatenate220 RTMPose2D distances/bends,220 gated3D distances/bends and an explicit world-availability bit. If world output fails, its feature block is zero with flag0 while the original2D block remains. If RTMPose fails, the whole observation is unavailable. This is missing-feature handling, not invented3D joints.

Pixels localize joints, while the chord head receives only joint relationships. There is no RGB embedding, source identity, guessed fret origin, verified pressure or physical finger/string/fret-contact supervision. The two prior component probes remain separate: Task aligned15/30 failed; direct landmark30/30 passed. Availability and pretrained presence are not ground-truth pose accuracy.

Training keeps all1,526 native fields: C466/G385/D362/other313. These comprise1,058 original TA fields plus155 Albert C/G/D and313 named other-chord photos;42 missing labels are excluded. Three-way heads omit the313 negatives; rbf4 includes them. This head fits1171 usable eligible rows. Family-wide usable fields:1469; usable class counts:{'C': 454, 'D': 341, 'G': 376, 'unknown': 298}. Gated world counts:{'C': 417, 'D': 264, 'G': 358, 'unknown': 291}. Validation has58 fields, family usable58, world available55. Exact native pixel/label/group/RGB-control checks reproduce the previous experiment; no exact overlaps or duplicate conflicts were found. Unresolved public-person and near-duplicate overlap still limits claims.

### New controlled change:working-finger column subset

Actual runtime descriptor size:289. The full441D block described above is extracted identically, then only the declared wrist/working-finger pair distances and bends plus world-availability flag remain. The four-finger subset excludes thumb relationships; the three-finger subset also excludes little-finger relationships. No new extraction,targets,weights,masks or control predictions. The source cache column list is preserved in data_audit.json.

## Training and pre-comparison selection

Class/corpus/capture-group balanced ridge or Gaussian kernel ridge uses training-only mean/std, floor.05 and clip±12. Scores are positive-part-normalized ridge outputs, not calibrated confidence. Four tutorial training instructors define held-instructor folds; the102 frames average into51 held shapes. G>=9/17,D>=13/17 is the CV floor, then rank C,F1,stronger regularization,smaller gamma. Photos remain training data in each fold; this is not proof of new-person photo generalization. Every candidate is retained below.


|Gamma|Regularization|CV C/G/D out of17 each|Macro F1|G/D guard|Chosen|
|---|---|---|---|---|---|
|0.25|0.01|17/13/17|0.9275|True|False|
|0.25|0.1|17/15/17|0.9606|True|False|
|0.25|1.0|17/15/17|0.9606|True|True|
|1.0|0.01|17/15/17|0.9606|True|False|
|1.0|0.1|17/14/17|0.9492|True|False|
|1.0|1.0|17/15/17|0.9606|True|False|
|4.0|0.01|17/15/17|0.9606|True|False|
|4.0|0.1|17/15/17|0.9606|True|False|
|4.0|1.0|17/14/17|0.9492|True|False|

A separate C-only safeguard uses the old58-photo validation set and fixed RGB reference. It preserves every previously correct G/D observation, then maximizes C gain,fewer overrides,higher threshold. If no positive gain exists,1.01 disables it. This threshold is frozen before footage scoring. Standalone results remain visible.


|C threshold|Correct G/D preserved|C gain|Overrides|Validation C/G/D|
|---|---|---|---|---|
|0.4|True|1|9|6/2/8|
|0.5|True|1|9|6/2/8|
|0.6|True|1|5|6/2/8|
|0.7|True|1|4|6/2/8|
|0.8|True|0|0|5/2/8|
|0.9|True|0|0|5/2/8|
|0.95|True|0|0|5/2/8|
|0.99|True|0|0|5/2/8|
|1.01|True|0|0|5/2/8|

Selected threshold **0.7**; validation C gain **1**. Raw validation C/G/D=5/9/9 out of6/9/9; other-chord rejection=2/34.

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
|Will40 frames|New raw joints|12/13/14|
|Will40 frames|New safeguarded|1/11/14|
|HF43 photos|Fixed RGB|12/7/11|
|HF43 photos|Prior2D rbf3|8/12/11|
|HF43 photos|New raw joints|8/11/10|
|HF43 photos|New safeguarded|13/7/11|


|Partition|Native frames|Usable frames|Raw frame C/G/D|Raw unknown calls|
|---|---|---|---|---|
|external|60|60|10/20/20|0|
|hf_test|43|33|8/11/10|12|
|secondary|40|40|12/13/14|0|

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
|C|12|0|1|0|
|G|0|13|0|0|
|D|0|0|14|0|
|unknown|0|0|0|0|

### HF photos

|True chord|Pred C|Pred G|Pred D|Pred unknown|
|---|---|---|---|---|
|C|8|0|0|6|
|G|1|11|0|2|
|D|0|1|10|4|
|unknown|0|0|0|0|

## Speed, reproducibility and interpretation


|Measured CPU path|Median ms|p95 ms|
|---|---|---|
|raw|39.86|45.61|
|combined|70.47|76.39|

Each path uses the same10 available fields,10warmups,100 sequential calls; Torch4,OpenCV2,ORT2 andLiteRT2 threads. Raw includes localization,2D joints,aligned landmark network,feature construction and chord head. Combined adds RGB reference and C safeguard. World-only still needs RTMPose to supply its crop. Startup,camera,capture,calibration,smoothing and actual chord-transition response are excluded. The inherited single-head latency.json times rbf4; latency_all_variants.json above is the applicable per-head benchmark. Neither establishes a live product demo.

The declared follow-up primary is four-finger rbf3. All other heads remain controls regardless of their scores; there is no retrospective primary switch. Preserve each loss against RGB and the stronger prior2D head. A3D estimate can be uncertain or wrong even with high presence, especially hidden fingertips. Finger-to-string/fret contacts and open/muted strings still require board geometry/contact supervision. These models recognize shapes; they cannot honestly output verified physical contacts. Original frozen code,assignment,environments,reserves and app defaults remain unchanged.

Model SHA256:94e1a8cc6871af47109cc5b22aebbb4a5efba7ff1081b0efd7110f0327fb55fb. Descriptor:hybrid_working_fingers_four_v1. Feature cache SHA256:967724bc4e1025b7bfa6f4afcfcc2ff20285335ad11697b47d25279b3c34a58a. All states/thresholds and65 public source/algorithm files were pinned before scoring; four local model assets are pinned separately. Unwrapped fitted arrays remain private and exact equality was checked after descriptor metadata. A standard-library independent recount verifies every CV choice,threshold decision,143 predictions,30 hold averages,metrics,G/D flags,baseline controls and frozen file hashes. Aggregate source/runtime provenance is public; raw public-source images,metadata and per-source joint ledgers remain local. The preceding world/fusion checks passed in both environments; this follow-up adds two focused checks for descriptor transformations or column mapping. Augmentation full app snapshot:138 tests,20 optional skips. The finger-subset suite is checked separately before publication.

## Stronger follow-up acceptance against unaugmented hybrid

Raw path passes strictly higher tutorial C with no C/G/D loss anywhere:False. Safeguarded path passes that stronger test:False. A pass against the older RGB guard alone does not make this follow-up better than the leading hybrid.


|Comparison|Unaugmented hybrid raw C/G/D|New raw C/G/D|Unaugmented safeguarded C/G/D|New safeguarded C/G/D|
|---|---|---|---|---|
|external|5/10/10|5/10/10|5/9/10|1/9/10|
|secondary|12/13/14|12/13/14|12/11/14|1/11/14|
|hf_test|8/10/11|8/11/10|14/7/11|13/7/11|

## Preserved follow-up protocol

# Working-finger relationship ablation — declared before fitting

The unaugmented hybrid rbf3 is strongest so far: raw tutorial C5/G10/D10,Will C12/G13/D14,HF C8/G10/D11; safeguarded C5/12/14 while retaining RGB G/D9/10,11/14,7/11. Mild geometric augmentation regresses Will C and does not raise raw tutorial C. A static10-C-hold audit shows the five misses all belong to one of two tutorial source groups (5/5 versus0/5). Two pretrained models agree broadly on projected geometry, but hidden/overlapping fingertips remain uncertain and no joint/contact ground truth exists. This is a source/camera/pose gap, not evidence that five unrelated C shapes failed independently. Audit does not alter labels or splits.

Hypothesis: pairwise relationships involving the thumb and unused fingers may encode nuisance grip rather than fretting shape. Test two fixed subsets of the existing hybrid441D descriptor. `four`:wrist0 plus all index/middle/ring/little joints5–20,136 pair distances plus8 bends in EACH2D/3D block, plus world-availability bit=289D. `three`:wrist0 plus index/middle/ring joints5–16,78 distances plus6 bends per block plus flag=169D. Both still normalize by wrist→middle-MCP9; preserve the existing world presence/missing checks. Four-finger retains the little finger used in some G shapes. Three-finger is a control that may erase useful G evidence; it must not be promoted if G worsens. No changed joint inference or invented contact labels.

Use exactly the frozen UNaugmented hybrid training/validation rows, all1,526 native fields, source/group weights, eligible positives/negatives,RGB controls, availability masks and complete denominators. Slice columns only, and assert equality to parent cache columns/rows. Keep all three heads linear3/rbf3/rbf4 and unchanged grids,CV guards,threshold safeguard. Predeclared overall primary:four-finger rbf3; three-finger rbf3 tests the extra finger exclusion,other heads are controls. Freeze all six states/thresholds/source/asset identities before the new143-frame comparison; score once with no retuning. Retain all failures.

Acceptance beyond the older RGB guard requires strictly higher tutorial C and no lower C/G/D count than the unaugmented hybrid rbf3 on any corresponding comparison unit. Report both raw and safeguarded paths independently, all unknowns, source-correlated holds,photo validation,CV and sequential median/p95 timings. Existing143 inputs are reused development data. Hand shape estimates cannot establish physical string/fret contact or new-player reliability. Preserve app/default,old source/reports,assignment,environments,reserves; no new user data,media,model downloads or dependencies. Add one tab per outcome and preserve the audit as a distinct diagnostic record.
