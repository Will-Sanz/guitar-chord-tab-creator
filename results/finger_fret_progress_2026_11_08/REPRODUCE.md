# Reproduce the geometry prototype

Use a Torch/torchvision CPU environment with numpy, Pillow, OpenCV and scipy. The project runtime environment can run geometry tests without Torch; the optional Torch tests verify training losses and checkpoint transfer. These runs reused the existing `cis581-p2` environment and installed no packages. Always run from the repository root. Raw photos stay ignored under scratch; their copyright/license is not established by public availability.

## Public source and frozen splits

`data/finger_fret_20261108/README.md` and its pinned manifests describe source acquisition. Fetch the initial pack with `scripts/fetch_finger_fret.py`; pass `--manifest data/finger_fret_20261108/extra_source_files.json` and a separate output root for the supplemental pack. Never combine roots before reproducing the 330-photo pilot. Preparation refuses to overwrite folders. The full preparation is:

```sh
python -B finger_fret_full.py --help
python -B finger_fret_full.py \
  --base-data scratch/finger_fret_20261108/prepared \
  --named-data scratch/finger_fret_20261108/prepared_named \
  --raw scratch/finger_fret_20261108/albert_data \
  --extra scratch/finger_fret_20261108/albert_extra \
  --labels data/finger_fret_20261108/labels.json \
  --output scratch/finger_fret_full_reproduction
```

The original 330 rows and labels, including the 58 validation and 25 test photos, remain frozen. The 263 added Nikon originals are training-only; all Nikon photos remain one unresolved source family. Forty-two originals lack chord labels, so only their pose labels are used. The manifests and checksums are included; images, CSVs and cached arrays are not redistributed.

## Training and selection

Each experiment directory retains its pre-fit protocol, history, checkpoints and selection. The first pilot compares random and read-only assignment initialization; the 256px pass reuses the selected pilot weights. Named models retain four source finger slots and six source string slots. The full-data pass initializes the named guitar model; the pretrained spatial encoder uses the project's cached ImageNet MobileNetV2 weights. Spatial refinement initializes the full-data named model. Example (use a new output folder):

```sh
python -B finger_fret_named.py train \
  --data scratch/finger_fret_20261108/prepared_full \
  --output scratch/finger_fret_spatial_reproduction \
  --initial-named results/finger_fret_full_2026_11_08/pose.pt --spatial
python -B results/finger_fret_named_2026_11_08/run.py calibrate \
  --data scratch/finger_fret_20261108/prepared_full \
  --output scratch/finger_fret_spatial_reproduction
```

All source-coordinate augmentation transforms every marker with the image. Head fitting only uses training coordinates, with missing-finger views weighted equally per original. Validation chooses checkpoint/threshold/regularization; `final_selection.json` records the comparison selected before held-out score inspection. A failed G/D guard is preserved, not treated as permission to promote.

## Evaluation and latency

`results/finger_fret_named_2026_11_08/run.py score --data ... --output ...` produces public photo predictions, the 30 fixed design frames and warmed-up CPU timing. It refuses to overwrite a public test score. Use `existing` only to resume a later footage/latency failure without rescoring the public test. Initial/refined anonymous models have their own score commands.

The 30 source videos/frames are the fixed selections in `results/finger_fret_2026_11_08/feasibility_selection.json`; sources are not part of Git. Native video frames use floor(seconds × fps). Hand crops use the selected source ROIs. Only the Hal closeup has a provisional initial manual board calibration, transferred to eight other frames with rejection checks. No ground-truth chord template fills a hidden finger.

`results/finger_fret_full_2026_11_08/score_reused.py --output RESULTS_DIRECTORY` compares the frozen named model with the unchanged RGB model on the old 143 development frames. Cached arrays are required locally. It is a reused-development diagnostic, not a new blind evaluation. Missing geometry remains unknown, including in two-frame hold averaging.

```sh
python -B -m unittest discover -s tests -v
python -B results/finger_fret_progress_2026_11_08/recheck.py
```

The independent recheck uses only the standard library and committed prediction ledgers/checkpoint hashes. It recounts public-photo and footage denominators, confusion matrices, per-class scores and unknown coverage. It does not claim to independently validate the source labels or physical contacts. Timing excludes camera capture, hand detection, calibration startup and smoothing; an actual one-second camera response has not been measured.
