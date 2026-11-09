# Reproduction and data boundaries

Run commands from the repository root. The two PROTOCOL.md files record the choices made before the new reused-footage scores. `evaluation_freeze.json` pins the executed comparison files and local model assets. `../guifir_geometry_2026_11_09/runtime_versions.json` records the actual isolated runtime; original assignment and app environments were not modified.

## Assets and preparation

Obtain GuiFiR through its [official release](https://github.com/kmu-ee-ailab/guifir_dataset), respecting its noncommercial research/education terms. Keep the archive at `scratch/guifir_access/GuiFiR.tar`, official train annotations under `scratch/guifir_access/annotations/`, and official split metadata under `scratch/guifir_access/metadata/`. The preparation code verifies the pinned archive, annotation and official-training membership. Do not rehost raw videos, annotations, metadata or the private monitoring ledger.

Download the two original ONNX SDK archives named in `../guifir_geometry_2026_11_09/pretrained_assets.json`, verify archive hashes, extract only the named `end2end.onnx` entries as `hand5.onnx` and `detector.onnx` under `scratch/guifir_model_20261109/assets/`, and verify model hashes. No publisher scripts are needed. The hand input is 256×256; the detector uses ONNX Runtime because OpenCV failed its NMS graph. See the asset manifest for the SDK metadata discrepancy.

The frozen [RTMPose Hand5 estimator](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) supplies 21 generic hand joints; its source training sets include COCO WholeBody Hand, OneHand10k, FreiHand2d, RHD2d and Halpe. Attribute OpenMMLab and the respective dataset authors and retain their applicable terms. These networks were not fine-tuned here. Only the small relationship models and chord heads were trained. Derived weights in this report are noncommercial research artifacts subject to source terms; the repository code license does not relicense the datasets or pretrained assets.

The completed original feature preparation executed commit `8a693ec`. Its receipt is `../guifir_geometry_2026_11_09/preparation_provenance.json`. Later changes added objective validation/public aggregate publication without changing the extraction math. Earlier failed/interrupted caches supplied no fitted weights. The refined cache replays exactly those images and cached joints, checking the original board reference before changing geometry; it preserves targets, masks and partitions.

With the recorded runtime activated, the command sequence is:

```sh
python -B guifir_relationships.py prepare
python -B guifir_relationships.py train
python -B guifir_grid.py prepare
python -B guifir_grid.py train
python -B results/guifir_geometry_2026_11_09/run.py calibrate
python -B results/guifir_grid_geometry_2026_11_09/run.py calibrate
```

For an exact historical feature-preparation replay, use the executed preparation module from `8a693ec`, then return to the frozen training/runtime files. Prepared caches and result checkpoints refuse overwrite. Chord calibration requires the existing original-view TA training cache and the native 58-photo validation inputs, whose provenance is recorded in `selection.json`. Training frames/augmentations stay within the same song family. GuiFiR official validation/test and MB reserves are unused.

## Frozen comparison and independent checks

After both calibrations, freeze file hashes and ONNX asset hashes before either `score` call. Do not re-select thresholds or models from the 143 reused footage frames. The actual freezes and prediction records are included. Score control then refinement sequentially so CPU timings are uncontended:

```sh
python -B results/guifir_geometry_2026_11_09/run.py score
python -B results/guifir_grid_geometry_2026_11_09/run.py score
python -B results/guifir_geometry_2026_11_09/recheck.py
python -B results/guifir_grid_geometry_2026_11_09/recheck.py
```

The rechecks use only the standard library and committed aggregate/derived results. They recount weak-label accuracy, baseline accuracy, fret error, weighted loss, checkpoint selection, validation correction guards, every footage decision, hold averaging, baseline reproduction and frozen file hashes. Raw GuiFiR labels remain ignored locally; aggregate per-string confusion matrices are public.

The primary is the refined joint+relationship model, declared before footage scoring. Both runs include a separately fitted joint/board-only ablation. The combined path can only rescue RGB predictions to C; it is not a standalone geometry recognizer. Missing geometry falls back to RGB. A correction with no validation C gain is disabled. Promotion additionally requires a strict tutorial C gain and no G/D count loss in any comparison partition. App defaults, demo and slides remain unchanged.

Latency includes detector, 21 joints, line/grid fitting, relationship MLP, RGB reference and correction. It uses 10 warmups and 100 calls across 10 actual hand fields. Capture, initial field setup, physical board calibration, temporal smoothing and chord-change response are excluded. This is CPU compute timing, not a live demonstration.
