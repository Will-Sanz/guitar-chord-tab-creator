# TA-guided model update — November 8, 2026

The selected model improves the reused tutorial development score to **20/30 holds (66.7%, macro F1 .583)** and Will’s reused recordings to **25/40 frames (62.5%, macro F1 .505)**. Most of the gain is G. **C remains unresolved: 1/10 tutorial holds and 0/13 Will frames.** These are development results, not a new blind test. No default model is replaced.

## Before and after

| Model | Jo/Megan holds | Will frames | Supplied HF test images |
|---|---:|---:|---:|
| Previous HF fine-tune | 15/30 (50.0%) | 14/40 (35.0%) | 31/43 (72.1%) |
| New selected image model | **20/30 (66.7%)** | **25/40 (62.5%)** | 30/43 (69.8%) |

The earlier frozen pilot already reached **19/30, F1 .556**, before the framing correction; its corrected version reached 18/30. The new tutorial result is only **one hold above the prior best**, not a large established improvement. The prior HF frozen head reached 17/30 tutorial holds and 17/40 Will frames. The retained V5 also reached 17/40 Will frames. These differ in training recipe/data and are historical comparisons, not matched randomized trials.

| Tutorial class | Previous HF fine-tune | New selected model |
|---|---:|---:|
| C | 9/10 | **1/10** |
| G | 0/10 | **9/10** |
| D | 6/10 | **10/10** |

Will: C **0/13**, G **11/13**, D **14/14**. The new model trades away the previous HF model’s C behavior for G/D performance. On supplied HF test images, C is 12/14, G 7/14 and D 11/15; its one-image decline is retained. No claim that C recognition is fixed.

## What was tested

| Change | Implementation and outcome |
|---|---|
| More public data | Added 763 C/G/D TRAIN images from [Manuel Keck’s project](https://github.com/manuelkeck/Guitar_Chord_Classifier/tree/4119743ef90f8769a950e15a9a3e6967e476ebcc), alongside 193 cleaned HF images and 102 tutorial training frames. Equal corpus/instructor/class/capture weighting limits domination by repeated frames. |
| Rotation / translation | Identity plus three seeded affine views/original; ±18° rotation, scaling and bounded translations retain the complete field. Joint labels use the same matrix. **1,058 originals → 4,232 training views**. This did not beat the unaugmented pooled model. Roll/translation is not a full simulation of out-of-plane camera perspective. |
| Direct hands / line fitting | New image models use RGB, with no Canny descriptor. Semantic alternatives use 62 normalized joint/angle/tip-distance features and optionally 13 dominant-line orientation/relative-coordinate features plus a detection flag. Grayscale line segments are fitted into a direction family. This is an orientation proxy, **not measured finger/string/fret contact reconstruction**. |
| U-Net | Trained a fresh 120,813-parameter heatmap U-Net for eight epochs on **4,000 unique generic-hand training images**, with 512 other training-partition images for internal validation. [Ultralytics Hand Keypoints](https://docs.ultralytics.com/datasets/pose/hand-keypoints/) supplies MediaPipe-generated labels. Official validation stayed unused. The selected epoch-8 checkpoint reached 82.8% joint agreement within 10% of the crop width, but only **2/62 guitar fingertip hits**, versus the existing assignment U-Net’s 4/62 and MediaPipe’s 21/62 in the earlier diagnostic. Reject this checkpoint for guitar pose use; this does not reject U-Net as an architecture. |
| Real-time inference | Added an opt-in video/camera runner with one decision/second and a one-frame buffer. The selected CPU model is fast enough in recorded replay; hardware camera and physical chord-transition latency remain untested. |
| Transformer | Deferred. 4,232 augmented views are **not 4,232 independent chord images**; the separate 4,000 generic hand photos are not chord-labelled guitar images. Better guitar pose labels and source/person diversity come first. |

Generic-hand validation uses annotated joint bounds to crop inputs and computer-generated targets: it measures teacher agreement with an oracle hand ROI, not human-labelled accuracy or hand detection. Generic hand photos transfer poorly to occluded fingertips pressed around a guitar neck. The new U-Net emits points more often, but that does not make those points correct.

## Full comparison

All candidates use the same prepared source pool and declared training-instructor folds. "Previous sources" excludes Keck; "pooled" adds it. Validation inputs receive no augmentation. Original and augmented RGB batches contain the same 16 originals/all views, keeping optimizer steps per epoch equal. Each candidate selects epoch 10/20/30 by pooled hold macro F1 across four held-out training instructors. Public-source person identities are unresolved, so these folds do not establish global person independence. The selected candidate is chosen by those folds **before** encoding or scoring external development inputs.

| Candidate | Training-fold F1 | Tutorial holds / F1 | C / G / D correct (10 each) | Will frames | HF test |
|---|---:|---:|---:|---:|---:|
| Previous sources, RGB | 0.521 | 18/30 / 0.479 | 0 / 8 / 10 | 15/40 | 30/43 |
| Added source, RGB (selected) | 0.644 | 20/30 / 0.583 | 1 / 9 / 10 | 25/40 | 30/43 |
| Added source + augmentation, RGB | 0.600 | 18/30 / 0.488 | 0 / 8 / 10 | 17/40 | 30/43 |
| MediaPipe finger relationships | 0.517 | 7/30 / 0.244 | 0 / 2 / 5 | 0/40 | 3/43 |
| MediaPipe fingers + fitted lines | 0.610 | 8/30 / 0.299 | 0 / 3 / 5 | 0/40 | 3/43 |
| U-Net finger relationships | 0.193 | 14/30 / 0.433 | 2 / 4 / 8 | 10/40 | 13/43 |
| U-Net fingers + fitted lines | 0.329 | 13/30 / 0.387 | 1 / 5 / 7 | 12/40 | 17/43 |
| RGB + U-Net relationships | 0.619 | 19/30 / 0.517 | 0 / 9 / 10 | 18/40 | 30/43 |

Weighting detail: the implementation divides each corpus/instructor/class/capture weight equally among its available training views. For RGB, every original has exactly four views (or one in the unaugmented control), so this also balances originals within a capture. MediaPipe misses a variable number of views: its originals with more successful detections therefore receive more weight within a capture. This differs from the ideal original-then-view weighting in the frozen plan; the deviation is retained and does not affect the selected unaugmented RGB model.

Constant-class controls score 10/30 tutorial holds (33.3%, macro F1 .167), and 13/40 C/G or 14/40 D on Will. Missing MediaPipe hands count as unknown errors: tutorial hold coverage is 19/30 (63.3%), Will coverage is 0/40. On original training images it provides usable points on 75/102 tutorial frames, 24/193 HF images and only 1/763 Keck images. This limits the semantic alternatives before classification even starts. U-Net coverage is output availability, not joint accuracy. See [coverage](geometry_coverage.json).

![Development comparison, including the C regression](model_comparison.png)

## Timing and use

Recorded replay: 19 decisions over an 18-second lossless replay, median cadence 1.001 s. Preprocessing plus inference median **49.2 ms**, 95th percentile **61.8 ms**, maximum 99.8 ms. Replay arrival-to-decision p95 **147.0 ms**. Cold initialization/warm-up **2.13 s**, reported separately. One-Hz scheduling can add up to a second before computation; physical gesture-to-correct-chord delay was not measured. No camera or GUI was opened.

The selected model also exports to the existing `.pt` video/tab interface. Exported probabilities agree with the experiment head on all 143 scored frames (maximum difference below .000002; identical predictions). Existing defaults and historical demo files are preserved.

From the repository root, in an environment with the existing Torch/torchvision dependencies:

```sh
python -B live_relationships.py --video YOUR_VIDEO.mp4 \
  --model results/ta_feedback_2026_11_08/chord_fit/pooled_rgb.npz \
  --backbone results/ta_feedback_2026_11_08/rgb_backbone.pt \
  --roi LEFT TOP RIGHT BOTTOM
```

`--camera 0` replaces `--video` when you choose to run a camera trial. The normalized crop must contain the fretting hand/nearby fretboard. This emits C/G/D estimates and uncalibrated scores once/second; it does not recover exact sounding notes. For the existing annotated-video/reference-tab exporter, use `predict.py ... --model results/ta_feedback_2026_11_08/selected_rgb.pt --roi ...` with its usual options.

## Evidence and limits

- [Frozen pre-fit plan](PLAN.md), [sources/attribution](sources.json), [training start identity](training_start.json), [selection](chord_fit/selection.json), [checkpoints](chord_fit/), [raw predictions](score/predictions.csv), [metrics](score/metrics.json).
- [Independent standard-library metric recalculation](metric_recalculation.json) checks every frame/hold metric, every selected epoch and the chosen candidate, including unknowns and constant controls.
- [U-Net training history](pose_fit/history.json), [guitar fingertip diagnostic](pose_guitar_diagnostic.json), [runtime timings](runtime_summary.json), [export equivalence](export_consistency.json), [pipeline check](pipeline_audit.json).
- [Pre-fit corrections](pre_fit_corrections.json) preserve a caught OpenCV line-layout bug and an interrupted background-heavy crop run; neither was selected using chord evaluation scores.
- [Assignment integrity](assignment_integrity.json): all 25,221 file paths/sizes/mtimes and six critical hashes unchanged. No assignment code/checkpoint execution, package installs, MB scoring or GuiFiR validation/test access.
- Labels remain provisional and frames are correlated. Jo/Megan, Will and supplied HF test are reused/exposed development sets. Keck/HF public-source person overlap is unresolved. No confidence intervals or new-source success claim is justified by these small sets.
- Raw source images stay local. The hand dataset is listed as CC BY-NC-SA 4.0. Keck’s public repository has no standalone image/data license located; no raw images are redistributed. See source records for attribution and limitations.

Next: annotate actual guitar joints plus nut/fret/string geometry across several people and camera views, with held-out people for evaluation; fine-tune the pose model on those examples. Prioritize diverse C shapes and occluded fingertips. This is needed before a reliable finger-to-fret model or a transformer comparison.
