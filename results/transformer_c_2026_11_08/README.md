# C audit and pretrained transformer — November 8, 2026

**The tested transformer is not an upgrade. C did not improve, and G/D regressed. The current model and all defaults are retained.** The audit and training/comparison completed; the C-improvement goal remains unmet.

We trained new C/G/D classifiers on a **frozen pretrained DINOv2 ViT-S/14 encoder**, as proposed. Transformer blocks were not fine-tuned. The official pretrained encoder has about 21M parameters; [Meta’s implementation and weights](https://github.com/facebookresearch/dinov2) were pinned and verified, then used locally without installing packages or fetching code during inference. This result rejects this frozen-feature configuration, not every transformer architecture or future guitar-specific fine-tune.

## Results

| Set / model | C correct | G correct | D correct | Overall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Tutorial holds — Current RGB | 1/10 | 9/10 | 10/10 | 20/30 (66.7%) | 0.583 |
| Tutorial holds — Pretrained transformer | 1/10 | 6/10 | 7/10 | 14/30 (46.7%) | 0.421 |
| Tutorial holds — Fixed 50:50 blend | 0/10 | 8/10 | 10/10 | 18/30 (60.0%) | 0.481 |
| Will frames — Current RGB | 0/13 | 11/13 | 14/14 | 25/40 (62.5%) | 0.505 |
| Will frames — Pretrained transformer | 0/13 | 2/13 | 14/14 | 16/40 (40.0%) | 0.296 |
| Will frames — Fixed 50:50 blend | 0/13 | 3/13 | 14/14 | 17/40 (42.5%) | 0.350 |
| HF supplied test — Current RGB | 12/14 | 7/14 | 11/15 | 30/43 (69.8%) | 0.689 |
| HF supplied test — Pretrained transformer | 12/14 | 9/14 | 6/15 | 27/43 (62.8%) | 0.617 |
| HF supplied test — Fixed 50:50 blend | 12/14 | 7/14 | 8/15 | 27/43 (62.8%) | 0.622 |

On tutorial holds the transformer loses **3 G and 3 D** successes without gaining C. On Will it loses **9 G** successes and still gets **0/13 C**. Its supplied HF G score improves, but D falls from 11/15 to 6/15. The blend also fails. Both candidates therefore fail the requested [G/D non-regression and C-improvement checks](score/guards.json); neither is recommended. We did not change thresholds or choose a different candidate after seeing these outcomes.

![Accuracy and latency comparison](comparison.png)

## What the C image audit found

AI visual review covered **all 47 already-exposed C evaluation inputs** (20 tutorial frames, 13 Will frames, 14 HF images) plus 27 source-balanced training C/G/D examples. Model-visible images and source identities are listed in [audit inputs](audit_inputs.json); the [full findings](c_image_audit.json) distinguish visible evidence from hypotheses. Raw source galleries remain local and are not redistributed.

- C already has **415 original training images**, versus 319 G and 324 D. Many share captures/scenes; more adjacent C frames would not supply much new variety.
- The reviewed tutorial and Will inputs contain the visible fingers and nearby frets. No general empty-image or missing-hand crop failure was found. Some wrist/forearm boundaries and finger contacts are occluded; full hidden contact geometry cannot be verified.
- Will’s C view looks along/under the neck, with fingers overlapping in projection. Tutorial views also differ in neck tilt, palm exposure and illumination. The transformer still fails these C examples.
- Most HF C test images are recognized, but repeated wall/clothing/guitar scenes and transformed views also occur in training examples. This is compatible with source dependence, not evidence of independent-player recognition.
- These observations support viewpoint/visibility/source mismatch as hypotheses. They do **not** prove which image pixels cause the prediction or that C is intrinsically harder. No causal background masking or acoustic/human-label study was done.
- All labels, crops, examples and splits were kept unchanged for the architecture comparison. No difficult C examples were removed or relabelled.

## What was trained and how it was chosen

The same **1,058 originals** were used: 102 tutorial training frames from four instructors, 193 cleaned HF images, and 763 Keck training images. Same complete 224px padded RGB fields, ImageNet normalization, class order and source/class/capture weights as the current model; no additional augmentation in this comparison. Keck validation/test, MB reserve and GuiFiR evaluation remain unused. Public-source person overlap remains unresolved.

Predeclared grid: CLS features (384D) or CLS + mean patch features (768D); C loss multiplier 1 or 2; head epochs 10/20/30; pure transformer or a fixed 50:50 probability blend. Four known training instructors define whole-instructor held-out folds. The current model contributes its corresponding held-out fold predictions to blend selection. Heads use training-only normalization, AdamW .001/.01 and batch16. There are **24 CV configurations**, not an external-score search.

Candidates had to preserve training-fold G/D recalls (G9/17, D13/17), then maximize C recall and macro F1 with frozen tie rules. None of the 24 configurations exceeded the current model’s C11/17 in those folds. The selected configurations were:

| Family | Features | C multiplier | Epoch | CV C / G / D correct (17 each) | CV F1 |
|---|---|---:|---:|---:|
| Pure transformer | cls_mean | 1 | 10 | 11 / 9 / 13 | 0.655 |
| Fixed blend | cls | 1 | 30 | 9 / 10 / 13 | 0.627 |

The pure transformer was the primary family selected before evaluation. Both frozen selections were subsequently scored, with three constant-class controls. The external sets are reused development data; they did not enter model fitting or candidate selection, but cannot serve as a new blind test.

## Inference speed

Warm batch1 measurements used all **143 identical input crops**, the same shuffled order and the same local CPU with four threads. Timing includes Pillow preprocessing plus inference, excludes video decoding/camera exposure/interpreter startup. No concurrent model fitting. Every runtime prediction matched its cached score across all three methods.

| Model | Median | 95th percentile | Maximum | Load + warm-up* |
|---|---:|---:|---:|---:|
| Current RGB | 36.3 ms | 51.5 ms | 227.3 ms | 0.92 s |
| Pretrained transformer | 30.0 ms | 35.0 ms | 58.7 ms | 0.53 s |
| Fixed blend | 66.8 ms | 80.2 ms | 197.3 ms | 0.60 s |

*Load/warm-up is reported separately in a process with Torch already imported; it is not a complete application-launch measurement. Small timing differences between experiments also reflect input/host load. These are measurements on this machine, not cross-device guarantees.

The new transformer runner emitted **19 decisions**, median cadence **0.999 s**, in the existing 18-second lossless replay with a one-frame buffer. Replay preprocessing/inference p95 **61.3 ms**; replay-arrival-to-decision p95 **141.8 ms**. Startup including model imports/warm-up **1.25 s**. Replay scheduling/decoding adds overhead relative to the in-memory benchmark. No hardware camera or physical chord-transition latency was measured. Accuracy prevents recommendation despite adequate speed.

## Reproduce / inspect

Optional experiment only; the default/reference model is unchanged. From the repository root in an environment with the existing Torch, torchvision, NumPy, Pillow and OpenCV dependencies:

```sh
python -B transformer_chords.py setup
python -B transformer_chords.py live --video YOUR_VIDEO.mp4 \
  --model results/transformer_c_2026_11_08/fit/transformer.npz \
  --roi LEFT TOP RIGHT BOTTOM
```

The setup command downloads and verifies the pinned official source and 88.3 MB pretrained encoder into an ignored local cache. Inference uses this verified cache without network access. Camera input is available via `--camera 0` when you choose to test it; it was not opened here. Output is C/G/D estimates with uncalibrated scores and requires a fretting-hand/nearby-fretboard crop. It does not recover exact notes or detect every no-chord scene.

For refitting, use `transformer_experiment.py encode --split train`, then `fit`, then separately `encode --split evaluation` and `score`, with the prepared TA data. Exact commands/arguments are available via `--help`; [feature provenance](train_feature_provenance.json) identifies the original prepared arrays. Raw source data is local; source preparation/provenance is in the [prior experiment](../ta_feedback_2026_11_08/README.md).

## Verification and remaining work

- [Frozen plan](PLAN.md), [upstream assets and hashes](pretrained_assets.json), [training start](training_start.json), [selection](fit/selection.json), [score predictions](score/predictions.csv), [metrics](score/metrics.json), [guards](score/guards.json).
- [Independent metric recalculation](metric_recalculation.json) checks all 24 CV configurations, selected families/epochs, all six scored methods and every recommendation guard using a separate standard-library metric implementation.
- [Batch1 timing](timing.json), [per-input measurements](timing_samples.csv), [recorded one-Hz timing](runtime_summary.json). All 143 cached-vs-runtime predictions match per method, including the real dual-model blend.
- [Checks](checks.json) and [environment](environment.json). Training source hashes match the recorded Git snapshot. A later scoring compatibility fix accepts Git LF/CRLF changes in reference CSVs without permitting prediction-value changes; parameters and selection did not change. Reproduction with LF-normalized reference rows yields identical metrics/guards.
- [Assignment unchanged](assignment_integrity.json): 25,221 paths/sizes/mtimes and six critical hashes match the new task baseline. No assignment helper/notebook/checkpoint execution or package changes. Slides, old results, reserved data, original defaults and raw source images are preserved.

The next useful experiment is a **guitar-specific data and visibility improvement**: record matched C/G/D for each new person/setup, include C views with visible finger contacts, and label visible joints plus fretboard reference geometry. Small last-block transformer fine-tuning, higher-resolution native inputs and guitar-specific pose supervision remain untested; they should be evaluated with predefined G/D protection and an untouched player set. This run does not show that a larger architecture alone solves C.
