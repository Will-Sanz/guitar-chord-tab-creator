# hybrid rbf3 — completed frozen comparison

This predeclared PRIMARY passes the declared safeguarded development gate. Raw G/D preserved across the three fixed comparison groups: **True**. Safeguarded G/D preserved: **True**. Tutorial C improves after safeguarding: **True**. App/default unchanged. A passing small correction is development evidence, not a solved recognizer.

## Question, representation and data

Does adding3D finger shape improve the stronger2D semantic model? Concatenate220 RTMPose2D distances/bends,220 gated3D distances/bends and an explicit world-availability bit. If world output fails, its feature block is zero with flag0 while the original2D block remains. If RTMPose fails, the whole observation is unavailable. This is missing-feature handling, not invented3D joints.

Pixels localize joints, while the chord head receives only joint relationships. There is no RGB embedding, source identity, guessed fret origin, verified pressure or physical finger/string/fret-contact supervision. The two prior component probes remain separate: Task aligned15/30 failed; direct landmark30/30 passed. Availability and pretrained presence are not ground-truth pose accuracy.

Training keeps all1,526 native fields: C466/G385/D362/other313. These comprise1,058 original TA fields plus155 Albert C/G/D and313 named other-chord photos;42 missing labels are excluded. Three-way heads omit the313 negatives; rbf4 includes them. This head fits1171 usable eligible rows. Family-wide usable fields:1469; usable class counts:{'C': 454, 'D': 341, 'G': 376, 'unknown': 298}. Gated world counts:{'C': 417, 'D': 264, 'G': 358, 'unknown': 291}. Validation has58 fields, family usable58, world available55. Exact native pixel/label/group/RGB-control checks reproduce the previous experiment; no exact overlaps or duplicate conflicts were found. Unresolved public-person and near-duplicate overlap still limits claims.

## Training and pre-comparison selection

Class/corpus/capture-group balanced ridge or Gaussian kernel ridge uses training-only mean/std, floor.05 and clip±12. Scores are positive-part-normalized ridge outputs, not calibrated confidence. Four tutorial training instructors define held-instructor folds; the102 frames average into51 held shapes. G>=9/17,D>=13/17 is the CV floor, then rank C,F1,stronger regularization,smaller gamma. Photos remain training data in each fold; this is not proof of new-person photo generalization. Every candidate is retained below.


|Gamma|Regularization|CV C/G/D out of17 each|Macro F1|G/D guard|Chosen|
|---|---|---|---|---|---|
|0.25|0.01|16/14/17|0.9213|True|False|
|0.25|0.1|17/14/17|0.9397|True|False|
|0.25|1.0|17/14/17|0.9492|True|True|
|1.0|0.01|17/14/17|0.9407|True|False|
|1.0|0.1|17/14/17|0.9407|True|False|
|1.0|1.0|17/14/17|0.9407|True|False|
|4.0|0.01|17/14/17|0.9407|True|False|
|4.0|0.1|17/14/17|0.9407|True|False|
|4.0|1.0|17/14/17|0.9407|True|False|

A separate C-only safeguard uses the old58-photo validation set and fixed RGB reference. It preserves every previously correct G/D observation, then maximizes C gain,fewer overrides,higher threshold. If no positive gain exists,1.01 disables it. This threshold is frozen before footage scoring. Standalone results remain visible.


|C threshold|Correct G/D preserved|C gain|Overrides|Validation C/G/D|
|---|---|---|---|---|
|0.4|True|1|10|6/2/8|
|0.5|True|1|9|6/2/8|
|0.6|True|0|4|5/2/8|
|0.7|True|0|2|5/2/8|
|0.8|True|0|1|5/2/8|
|0.9|True|0|0|5/2/8|
|0.95|True|0|0|5/2/8|
|0.99|True|0|0|5/2/8|
|1.01|True|0|0|5/2/8|

Selected threshold **0.5**; validation C gain **1**. Raw validation C/G/D=5/8/9 out of6/9/9; other-chord rejection=2/34.

## Fixed exposed comparison — complete denominators

All six new heads and thresholds were frozen together before any world/hybrid143-frame prediction. Tutorial60 frames average into30 two-frame holds (10/chord); Will40 frames (C13/G13/D14); HF43 photos (C14/G14/D15). These sets were exposed in previous experiments and guide development. They are not fresh blind-player tests, and frames within a recording are correlated. Each model is scored once with no retuning.


|Comparison|Path|Correct C/G/D|
|---|---|---|
|Tutorial30 holds|Fixed RGB|1/9/10|
|Tutorial30 holds|Prior2D rbf3|5/10/10|
|Tutorial30 holds|New raw joints|5/10/10|
|Tutorial30 holds|New safeguarded|5/9/10|
|Will40 frames|Fixed RGB|0/11/14|
|Will40 frames|Prior2D rbf3|9/12/14|
|Will40 frames|New raw joints|12/13/14|
|Will40 frames|New safeguarded|12/11/14|
|HF43 photos|Fixed RGB|12/7/11|
|HF43 photos|Prior2D rbf3|8/12/11|
|HF43 photos|New raw joints|8/10/11|
|HF43 photos|New safeguarded|14/7/11|


|Partition|Native frames|Usable frames|Raw frame C/G/D|Raw unknown calls|
|---|---|---|---|---|
|external|60|60|10/20/20|0|
|hf_test|43|33|8/10/11|14|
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
|G|0|10|0|4|
|D|0|0|11|4|
|unknown|0|0|0|0|

## Speed, reproducibility and interpretation


|Measured CPU path|Median ms|p95 ms|
|---|---|---|
|raw|42.85|45.00|
|combined|75.46|79.43|

Each path uses the same10 available fields,10warmups,100 sequential calls; Torch4,OpenCV2,ORT2 andLiteRT2 threads. Raw includes localization,2D joints,aligned landmark network,feature construction and chord head. Combined adds RGB reference and C safeguard. World-only still needs RTMPose to supply its crop. Startup,camera,capture,calibration,smoothing and actual chord-transition response are excluded. The inherited single-head latency.json times rbf4; latency_all_variants.json above is the applicable per-head benchmark. Neither establishes a live product demo.

The declared primary is hybrid rbf3. All other heads remain controls regardless of their scores; there is no retrospective primary switch. Preserve each loss against RGB and the stronger prior2D head. A3D estimate can be uncertain or wrong even with high presence, especially hidden fingertips. Finger-to-string/fret contacts and open/muted strings still require board geometry/contact supervision. These models recognize shapes; they cannot honestly output verified physical contacts. Original frozen code,assignment,environments,reserves and app defaults remain unchanged.

Model SHA256:f9265b43697acec5eb26eb93acd58bd3c2f55d1bf3d5b2081c3a5f509f5032bf. Descriptor:rtm2D220_world3D220_presence1_v1. Feature cache SHA256:8406aaf6fc6a34ea26bc27640487477e79676195e21fbf721895fd380242dafc. All six states,thresholds and61 public source/algorithm files were pinned before scoring; four local model assets are pinned separately. Unwrapped fitted arrays remain private and exact equality was checked after descriptor metadata. A standard-library independent recount verifies every CV choice,threshold decision,143 predictions,30 hold averages,metrics,G/D flags,baseline controls and frozen file hashes. Aggregate source/runtime provenance is public; raw public-source images,metadata and per-source joint ledgers remain local. Initial syntax/import preflight failed before preparation and was corrected before all seven geometry/interface tests passed in both environments. Full app suite:136 tests,20 optional skips.

## Source records and preserved pre-fit protocol

[Complete selected candidates](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_hybrid_2026_11_09/selection.json),[prediction-derived metrics](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_hybrid_2026_11_09/reused_results.json),[native input audit](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_hybrid_2026_11_09/data_audit.json),[all-head timing](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_hybrid_2026_11_09/latency_all_variants.json),[independent recount](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_hybrid_2026_11_09/recheck.py).

# Gated3D finger relationships — declared before fitting or comparison

The preceding direct landmark-network diagnostic passes its fixed30-training-hold presence/coverage gate. This justifies two controlled classifier families, not promotion. Use the exact1,526 original native training fields/labels/groups and58 old photo-validation fields from the frozen2D graph experiment. No new annotations, source IDs in features, raw RGB chord embeddings, reserve or user data. Public source/near-duplicate identity uncertainty remains.

Family `world`:2103D pairwise joint distances and10 bend cosines, wrist-to-middle-MCP normalized, using the official pretrained landmark network on fixed RTMPose-aligned crops. Presence>=.5 and finite nondegenerate world geometry are mandatory; missing outputs are unknown and remain in denominators. Family `hybrid`:concatenate existing220D RTMPose2D graph, gated220D world graph and a one-bit world-availability flag (441D). If RTMPose fails, entire hybrid unavailable. If world fails, only its220 entries are zero plus flag0;2D remains available. This is an explicit missing-feature indicator, not imputed joint positions. Retain counts by class and dataset. No threshold/crop/feature search after scoring.

Reuse frozen joint_graph_experiment fitting/CV/safeguard/hold-averaging algorithms, class/corpus/source/group weights, gamma.25/1/4,regularization.01/.1/1,training-only scaling and all three heads linear3/rbf3/rbf4. Three-way models exclude313 known other-chord negatives, four-way includes them;42 missing labels remain excluded. Four tutorial training-instructor folds use G>=9/17,D>=13/17 guard, then C,F1,stronger regularization,smaller gamma. Old58-photo C-only threshold search preserves every correct RGB G/D and disables itself when no positive C gain. Full grid/unknowns/failures retained. Scores are uncalibrated positive-part ridge outputs.

Predeclared primary is hybrid rbf3, based on the already-known strong2D three-way result and the failure of earlier four-way heads. World rbf3 tests3D alone; linear3/rbf4 in both families remain reported controls. This primary is declared before this new extraction/fitting and is not chosen from new footage outcomes. Compare every result with both fixed RGB and the stronger previous2D rbf3, including HF C degradation. A passing safeguard must improve tutorial C,preserve RGB G/D in all three existing comparison groups,and show positive validation C gain. Raw G/D preservation is reported separately. Small gains or fallback-to-RGB are not a solved recognizer.

Extract hybrid once with the task-local hash-pinned LiteRT runtime, then derive world caches by exact column selection and availability mask. Verify old rows,RGB probabilities,labels and exact pixel-overlap audit are unchanged. Pin descriptors, model arrays, source/cache/input/runtime/asset identities. Freeze all six heads/thresholds and code before opening any new world/hybrid143-frame score; score each once with no retuning. Preserve unwrapped numerical arrays before descriptor metadata and verify equality. Keep new raw/combined predictions, tutorial holds,standard-library recount and all six sequential CPU median/p95 timings (10 fields,10warmups,100calls). Timings exclude camera,initialization,calibration,smoothing and chord-change delay.

No existing frozen source,default,assignment,environment or old report edits. Standalone fresh-process adapter only. A follow-up geometry/contact claim needs verified string/fret evidence;3D hand distances alone cannot establish it. Add one detailed report tab per new head plus the passing component probe. The exposed143 inputs are development comparisons, not a fresh blind-player benchmark.
