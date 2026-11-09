# Public-data route for the next geometry experiment

The user does not need to supply recordings or annotations. This source audit identifies public research data and an available pretrained hand estimator. No new model was trained in this update, and no improvement is claimed.

## Why the original Hugging Face data was insufficient for the geometry target

The [existing HF experiment](../hf_chords_2026_11_08/README.md) used all available C/G/D files at its pinned revision before cleaning: 400 training images became 193 usable training inputs (C130/G31/D32) after the documented exclusions/deduplication. Class folders teach chord names; those actual files supplied no dense joints, string/fret relationships or contact points. The full dataset's headline image count is not the count of independent, clean C/G/D geometry examples. Its nominal test split is already exposed development data.

The last joint/contact experiment used binary guitar press states with generic hand-pose supervision. It did not train directly against per-string/fret targets. Training those physical relationships is a more direct next experiment than another generic-contact expansion.

## Verified sources

| Source | What it supplies | Checked access / limit |
|---|---|---|
| [GuiFiR](https://github.com/kmu-ee-ailab/guifir_dataset) | Guitar video, detected hand/neck boxes and weak per-string fret labels | Actual local training file: **29,051 rows from 900 clips**. All 900 training videos are present in the pinned cached archive (527 MB of training media). No dense training joint coordinates. Dataset assets are noncommercial research data; code MIT is separate. |
| [HInt](https://github.com/ddshan/hint) | Real-image 21-joint keypoints and occlusion labels | Official partial release includes New Days/VISOR images; Ego4D images need separate access. The direct archive's TLS verification failed in this environment, so it is a documented candidate, not an acquired dataset. |
| [Rendered Handpose Dataset](https://lmb.informatik.uni-freiburg.de/resources/datasets/RenderedHandposeDataset.en.html) | **41,258 training samples**, 21 joints, visibility, depth, segmentation and camera calibration | Publisher download and research-only terms verified. Generic synthetic hands, not guitar contact truth. Full archive not newly downloaded. |
| [RTMPose Hand5](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) | Public pretrained 21-joint model and ONNX export trained with five public hand datasets | Official asset links verified. A practical initialization/detector alternative to the course checkpoint and MediaPipe-only crop requirement; not yet evaluated here. This proposed 2D route does not require MANO assets. |

GuiFiR's training annotations contain hand boxes on 28,875 rows and neck boxes on 29,049 rows. The boxes are detector outputs, not human-verified geometry. There are 10,064 no-capo rows. **24,056/29,051 rows label just one played string.** The publisher defines 20 as a string not played: its physical press is unknown, not a negative contact label. The sparse labels do not specify all fingers in a chord or provide image contact coordinates. String order and capo conventions still need checking before physical-grid supervision; begin with no-capo data. Official GuiFiR validation/test and MB reserves remain unopened/unused.

## Next experiment using public data

1. Check the public pretrained hand model on existing guitar fields, with confidence/occlusion handling and missing observations retained. Use the public hand datasets only where their supervised labels actually apply; predictions are not ground truth.
2. Build training examples from GuiFiR's official training clips and the already acquired per-finger guitar press/string/fret source. Split internal monitoring by original recording/source group, not adjacent frames; exclude official reserves. Check physical string order, label timing and visible board geometry before fitting.
3. Train against played-string fret targets with unobserved strings masked. Combine joint/fretboard estimates with that supervision and preserve the distinction between a fingertip, a string-cell estimate and verified physical contact. Do not relabel single-note rows as fully specified C/G/D poses.
4. Select on training/internal monitoring only, freeze, then run the unchanged C/G/D gates. The current model remains available unless C improves without losing G/D. Existing 143-frame scores remain reused diagnostics, not a blind benchmark.

This is a workable public-data path to investigate, not proof that public labels alone guarantee the target accuracy. Dense guitar contacts remain missing, so the next model must handle partial supervision rather than require user-provided recordings or pretend those coordinates exist. [Aggregate audit and source hashes](source_audit.json) record what was actually verified; no raw media or annotation arrays are redistributed.
