# GuiFiR + pretrained joints: completed comparison

**Outcome: useful localization experiment, but no candidate meets the full promotion gate.** The safeguarded primary preserves every G/D count and improves Will C from 0/13 to 1/13. Tutorial C remains 1/10, so the required tutorial improvement fails. The raw primary reaches tutorial C5/10, G10/10, D10/10, but loses eight Will G frames. App defaults remain unchanged. The joint/board-only ablation gives the same safeguarded results; this run does not establish a benefit from the GuiFiR-trained relationship stage.

## What was trained

A frozen public RTMDet hand detector and RTMPose Hand5 estimator locate 21 joints. A small model learns six source-index string/fret distributions from 281 joint/board features; separately trained C/G/D heads use those features and learned fret probabilities. The learned relationship model receives no RGB embeddings. Images still supply joint and line/ridge localization evidence. This is weak relationship training with a pretrained joint model, not fine-tuning the full joint network or reproducing the publisher’s complete GuiFiR method.

The control uses uniform relative fret spacing. The predeclared primary fits line evidence near fingertips, joins fragmented fret crossings, and uses actual estimated wire intervals. Both retain the same inputs, labels, missing masks and partitions. First-visible fret origin, nut-side direction, six string references and finger-to-board coordinates remain estimates; they are not verified contacts or physically numbered strings/frets.

## Data and component results

- Official GuiFiR training only: **10,064 native no-capo frames from 389 clips**, 18,911 views including training augmentation; 17,841 views have usable estimated geometry.
- 33 training song families and 3 internal monitoring song families; 17,763 training views and 1,148 native monitoring frames. 69 preprocessing failures remain in the denominator. Source-person and original-video independence are unresolved.
- Moderate fixed rotation, translation, scale and brightness augmentation affects training only. Sibling views and clips stay in the same song family. Capo examples are excluded because absolute/relative label conventions remain unresolved.
- Audio-derived weak tablature supervises only known played strings. Value20 means unplayed and is masked; it is not a negative contact label. Open-string0 has no pressed finger cell. Source array orientation has not been independently established as physical low/high E.
- Official GuiFiR validation/test and MB reserves remain unused. Chord calibration uses the existing 1,058 original-view training fields and old58-photo validation set; no footage threshold/model tuning followed scoring.

| Model | Selected epoch | Known-string fret accuracy | Constant-fret baseline | Mean absolute fret error* |
|---|---:|---:|---:|---:|
| Uniform control | 10 | 48.3% | 47.4% | 1.32 |
| Fret-interval primary | 10 | 47.2% | 47.4% | 1.54 |

*1,307 known monitoring string targets; missing predictions count incorrect and incur20 fret-error units. Both models selected epoch10 by monitoring weighted loss from epochs10/20/30. This partial-label metric does not measure complete chords or exact physical contact mapping. Only three monitoring song families contribute, so generalization is uncertain.

## Primary chord comparison

Counts are correct C/G/D among all listed holds/frames, including missing detections. “Combined” keeps RGB and allows only a high-confidence C correction selected on photo validation. “Raw” uses the new geometry/relationship head alone. No raw-model changes followed these scores.

| Data / unit | Model | C | G | D |
|---|---|---:|---:|---:|
| Tutorial / 30 holds | Current RGB | 1/10 | 9/10 | 10/10 |
| Tutorial / 30 holds | Raw primary | 5/10 | 10/10 | 10/10 |
| Tutorial / 30 holds | Safeguarded combination | 1/10 | 9/10 | 10/10 |
| Will / 40 frames | Current RGB | 0/13 | 11/13 | 14/14 |
| Will / 40 frames | Raw primary | 6/13 | 3/13 | 14/14 |
| Will / 40 frames | Safeguarded combination | 1/13 | 11/13 | 14/14 |
| HF / 43 frames | Current RGB | 12/14 | 7/14 | 11/15 |
| HF / 43 frames | Raw primary | 8/14 | 10/14 | 11/15 |
| HF / 43 frames | Safeguarded combination | 12/14 | 7/14 | 11/15 |

Estimated geometry was available for60/60 tutorial frames,40/40 Will frames and33/43 HF frames in both runs. Availability means finite heuristic geometry, not independently verified localization/contact quality. Ten missing HF observations remain errors in the raw path and fall back to RGB in the combined path. Tutorial decisions average the two frames of each hold.

## Control and ablation results

| Experiment / features | Tutorial raw C/G/D (each /10) | Will raw C/G/D (/13,/13,/14) | HF raw C/G/D (/14,/14,/15) | Combined C: tutorial / Will / HF | G/D preserved in combined? |
|---|---|---|---|---|---|
| Uniform control / relationships | 8/8/9 | 10/0/14 | 8/12/9 | 1 / 0 / 12 | True |
| Uniform control / pose_only | 8/8/9 | 13/2/14 | 7/13/9 | 1 / 1 / 12 | True |
| Fret-interval primary / relationships | 5/10/10 | 6/3/14 | 8/10/11 | 1 / 1 / 12 | True |
| Fret-interval primary / pose_only | 5/10/10 | 11/2/14 | 8/9/10 | 1 / 1 / 12 | True |

On photo validation, both control heads select epoch10/Cweight1/threshold.99; both refined heads select epoch20/Cweight1/threshold.99. Each adds one correct C (5/6→6/6) while preserving the two correct G and eight correct D. There are34 other-chord validation examples; the combined RGB path still labels them C/G/D and rejects none. This is not open-set recognition. Selection candidates and every decision are retained in selection/validation/prediction ledgers.

Neither experiment improves tutorial C after the safeguard, so both fail the predeclared promotion criterion. The raw primary’s tutorial gain is promising but cannot outweigh Will G regression or HF C regression. The ablation shows that adding learned GuiFiR fret probabilities did not improve the safeguarded outcome. These are reused development comparisons, not a new blind evaluation or evidence of player-independent accuracy.

## CPU speed

| Pipeline | Median | p95 |
|---|---:|---:|
| Uniform control: complete combined path | 69.3 ms | 73.1 ms |
| Fret-interval primary: complete combined path | 73.1 ms | 79.9 ms |
| Current RGB, same refined-run fields | 30.3 ms | 32.7 ms |

Measured sequentially on this macOS arm64 machine, CPU only,100 calls over10 actual fields after10 warmups (Torch4/OpenCV2/ORT2 threads). The complete path includes detector,21 joints, grid fitting, relationship model, RGB reference and chord correction. It excludes capture, initial field setup, physical board calibration, smoothing and actual chord-change delay. The compute is comfortably under one second per field; a live one-second response has not been tested. CPU brand could not be read with current permissions.

## Why this is still limited, and the next fix

The component accuracy barely beats, or falls below, a constant fret predictor. More frames alone have not supplied missing physical supervision. Sparse audio tabs do not say which fingertip touches which string, generic joints are not finger-pad contacts, and our relative first-visible-wire reference is not the absolute fret numbering in the targets. Incorrect wires or string orientation can give a plausible-looking but wrong geometric representation. These are measured representation/label limitations and plausible failure mechanisms; this run does not isolate their individual causal contributions.

The next focused experiment should establish source string order and a numbered nut/fret grid from public training assets, audit actual contact-to-cell errors on an independently labeled subset, and use guitar-specific synthetic joint/contact/grid supervision where public release terms permit. Calibrate uncertainty in the physical mapping before adding a larger transformer or more unverified weak labels. Use public assets; no new user recordings or labels are required. Preserve the RGB reference until C gains transfer across sources while retaining G and D.

## Verification, provenance and boundaries

- Both model/head selections and 64 code/result/input-model hashes plus 2 ONNX hashes were frozen before either new 143-frame score. Both were scored once; no changes followed scoring.
- Independent standard-library rechecks pass for component aggregates, weighted losses, epoch/head/threshold selection, every validation/footage decision, hold averaging, baseline reproduction and no-G/D-loss flags. See the two `recheck.py` files.
- App suite:120 tests,20 optional skips. Isolated training suite:68 tests, zero skips. Four historical result rechecks pass. All 25,221 original assignment files retain exact file sets/sizes/mtimes and critical hashes; original environments remain unchanged.
- Failed/interrupted attempts are retained locally: detector OpenCV Gather failure, long-segment preparation, insufficient-wire refinement, and empty-support refinement. None supplied fitted checkpoints. Actual preparation execution receipts and the ONNX metadata correction are included.
- Raw GuiFiR media/metadata/annotations and per-row monitoring targets remain ignored locally. Public files contain aggregate monitoring counts, derived weights and existing chord-evaluation decisions only.

Data source: An, Chung, Park and Lee’s [GuiFiR official release](https://github.com/kmu-ee-ailab/guifir_dataset), revision e707e5167ec3e495ebffe539c5d6060ec203b9ce. Respect its noncommercial research/education terms and prohibition on raw redistribution. Public pretrained source: [OpenMMLab RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose). Weights retain applicable source restrictions; repository MIT code licensing does not relicense source assets.

See [reproduction instructions](REPRODUCE.md), [pre-score protocol](PROTOCOL.md), [control protocol](../guifir_geometry_2026_11_09/PROTOCOL.md), [asset URLs/hashes](../guifir_geometry_2026_11_09/pretrained_assets.json), model-selection records, aggregate monitoring matrices, freezes, all prediction ledgers and latency records in the two result folders. App defaults, original models, slides and demo were preserved. Physical contact accuracy and live capture-to-decision timing remain unverified.
