# Third instructor, fixed model: the added data hurts overall

November 1, 2026. We added **36 JustinGuitar training frames**, balanced at 12 per
C/G/D, to the existing 72 Andy/Tony frames. Training now has three instructors,
108 frames and 36 frames per class. The primary model remains the same 512-D
grayscale plus Canny descriptor, edge weight 1, Euclidean 3-NN, 2 fps and no
smoothing, rejection, alignment, audio, HOG or classifier change.

**Decision: reject this data addition as an improvement for the current model.**
Keep the 72-frame V5 checkpoint as the better visual reference. Preserve the
audited new footage and the 108-frame experimental checkpoint for later research;
do not silently remove samples or retune this run after seeing its errors.

## Same benchmark, before and after

All 40 development timestamps, labels, crops and source files are unchanged.

| Measure | Two instructors / 72 training frames | Three instructors / 108 training frames |
| --- | ---: | ---: |
| Correct frames | 17/40 | 10/40 |
| Accuracy | 42.5% | 25.0% |
| Macro F1 (primary metric) | 0.315 | 0.148 |
| G recall | 0/13 | 0/13 |
| C recall | 3/13 | 10/13 |
| D recall | 14/14 | 0/14 |
| Original-recording majority correct | 1/3 (D) | 1/3 (C) |

The net loss is seven correct frames, or **17.5 percentage points**. Seven C
errors are fixed, but all 14 previously correct D frames become errors. G stays
wrong. Three predictions remain correct and 16 remain wrong. These correlated
frames come from one validation guitarist and three original recordings; this
does not establish statistical significance or broad generalization.

The other pre-existing descriptors were retained as diagnostics, not substituted
as a new primary model after scoring:

| Fixed variant | V5 accuracy / macro F1 | V7 accuracy / macro F1 |
| --- | ---: | ---: |
| Broad grayscale | 32.5% / .217 | 32.5% / .170 |
| Tight grayscale | 32.5% / .164 | 32.5% / .164 |
| **Tight grayscale + edges (primary)** | **42.5% / .315** | **25.0% / .148** |
| Background control | 32.5% / .164 | 37.5% / .287 |

Constant D gets 35.0% / .173 on these labels. The added-data hand model is worse
than both that trivial baseline and the background control; do not describe it
as improved chord-shape recognition.

## What changed in the neighbors

`source_influence.json` recomputes the same fixed 3-NN neighborhoods. Before the
addition, all 120 neighbor slots (40 frames times three neighbors) came from Tony.
Afterward, Justin occupies 84 slots across 30 frames; Andy occupies none.

For every C/D validation frame, all three nearest examples become Justin's.
His C examples occupy 53 slots and G examples 31; his D examples occupy none.
Median nearest distance decreases from about 1.630 to 1.597 even as accuracy falls.
Thus the new examples are numerically closer but often carry the wrong class.
This explains the neighbor displacement. It does not identify whether view,
fingering, crop placement, lighting or background caused those similarities.

The useful next question is which visual normalization/representation makes
similarity follow the held chord, rather than collecting more near-identical
frames or treating a lower distance as calibrated confidence. Any such change
needs its own fixed-data comparison.

## New footage and verification

The official JustinGuitar channel supplies three separate lessons from one
instructor. One shared broad, tight and background ROI is used across all three.

| Chord | Source and selected interval | Samples |
| --- | --- | ---: |
| C | [BC-132](https://www.youtube.com/watch?v=RBYqdBqogo4&t=84s), 84-90s | 12 |
| G | [BC-131](https://www.youtube.com/watch?v=gEzwpqmt2gc&t=82s), 82-88s | 12 |
| D | [BC-111](https://www.youtube.com/watch?v=yh6sPqDEZCY&t=120s), 120-126s | 12 |

Samples are start-inclusive/end-exclusive at 2 fps. Every full frame has an
explicit diagram supporting the intended held shape (C x32010, G 320003,
D xx0232). All 36 full frames and 108 model crops were visually reviewed before
scoring, including an independent AI review. Diagrams/names lie outside every
model input. No visible capo is present. The acquired streams are silent, so
spoken labels, actual tuning, physical string pressure and sounded voicing are
not independently verified. This is source-confirmed intended chord identity,
not independent human or acoustic ground truth.

The original preview helper rounded pixel boundaries while the unchanged runner
truncates them. The verifier caught this before any score. Exact runner crops
were regenerated, all 144 PNGs were compared to fresh source pixels, and all
corrected crops were re-reviewed. Numeric ROIs, source intervals and model code
never changed. The old preview ledger is retained as history; the exact input
ledger and correction are pinned in the final protocol.

Pre-score caveats remain visible: a nonfretting pointing finger enters some G
crops; D has different vertical placement and a light background, unlike C/G.
All 25,092 source-video frames decode. Files are SHA256-pinned, with official
URLs and acquisition/version/format records. No explicit reuse license was
returned, so raw videos and audit images remain local and ignored by Git.

## Integrity, artifacts and reproduction

The independently verified checks establish that:

- All original 112 sample records are an exact prefix, including all 72 original
  training and 40 validation records. Only 36 train-only Justin rows are appended.
- Source/instructor grouping, exact decoded cross-split checks and all 16 used
  source hashes pass. MB remains reserved; GuiFiR is unused.
- Core, crop and experiment code matches preflight. All eight old training/
  validation descriptor hashes match bit-for-bit. All four baseline metrics and
  predictions reproduce using only the old 72 training rows.
- All four new metrics and predictions reproduce. The experimental model contains
  108 training rows only; it does not replace a default or the better V5 model.
- All 39 existing tests pass. `compare.py` adds assert-based experiment checks
  and verifies its saved model using the actual application loader.

`comparison.json`, `predictions.csv`, `sample_manifest.json`, `source_influence.json`
and `independent_result_audit.json` retain the evidence. The experimental model is
`tutorial_edges_3instructors.npz`; its regression is explicit in this document.
The final input/provenance specification is `data/online_pilot/protocol_v7.json`;
the hypothesis/settings were recorded in `data/online_pilot/experiment_v7_plan.json`
before new-source scoring.

```sh
.venv/bin/python online_experiment.py \
  --protocol data/online_pilot/protocol_v7.json --output scratch/new_v7
.venv/bin/python results/online_pilot_v7/compare.py --results scratch/new_v7
.venv/bin/python -m unittest discover -s tests -v
```

Choose a new output folder. On a fresh checkout, acquire Justin's public files
first using `new_sources/justin_acquisition.json` (under `data/online_pilot/`).
For zsh, quote the package name `"yt-dlp[default]==2026.10.26"` and each YouTube
URL in those commands. They require the recorded downloader and a Node runtime;
adjust its path for your machine. Justin records are in `local_sources` because
they are locally acquired public streams rather than permanent direct media
URLs. Do not substitute a watch-page URL for a media download. YouTube may later
re-encode the format; a differing hash requires a new reviewed data revision.

No source, crop, feature or classifier was adjusted after viewing V7 scores.
No TA message, submission, push or default-model replacement was performed.
