# Frozen MobileNet visual feature diagnostic

**Decision: reject this fixed pretrained encoder setup as an improvement.**
The foreground result collapses to G, while background features score higher.
Nothing here establishes better chord recognition across players.

The procedure was written in `procedure.json` before real-image feature
extraction and scoring. No model, layer, crop, regularization, or parameter
sweep was performed. No reserved evaluation footage was opened.

## Fixed setup

- Exact V5 protocol: 72 training and 40 validation frames. Video hashes,
  intervals, row ordering, and every original control result reproduce exactly.
- [ONNX Model Zoo MobileNetV2](https://github.com/onnx/models/blob/main/validated/vision/classification/mobilenet/README.md),
  pretrained on ImageNet and frozen. Model card lists Apache 2.0. No chord
  fine-tuning or installation of dependencies was performed.
- Official weights revision `23a2a25eaaa6fcd61865414c8a1acf13dda66b7a` at
  [onnxmodelzoo/mobilenetv2-12](https://huggingface.co/onnxmodelzoo/mobilenetv2-12).
  File size: 13,964,571 bytes. Verified SHA-256:
  `c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5`.
- Feature: 1,280-dimensional pooled representation from `GlobalAveragePool_97`,
  graph tensor `464`, L2 normalized. The final ImageNet class-score layer
  `Gemm_104` is excluded. Tensor names were checked against the graph before
  reading the benchmark images; OpenCV 5 exposes the tensor as `464`.
- [Official preprocessing operations](https://github.com/onnx/models/blob/main/validated/vision/classification/imagenet_preprocess.py):
  RGB, bilinear resize with shorter side 256, center crop 224, float pixels
  scaled to 0-1, ImageNet mean/std normalization, NCHW. The existing V5 hand and
  background ROIs remain unchanged and shared across each creator's classes.
- Primary classifier: existing Euclidean 3-NN using training examples only.
  Secondary diagnostic: one fixed LinearSVC with C=1, no tuning. Both are
  applied independently to hand and background features.

## Results

| Input and classifier | Correct frames | Macro F1 | Recall G | Recall C | Recall D | Original recordings correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hand, 3-NN | 12/40 (30.0%) | 0.154 | 12/13 | 0/13 | 0/14 | 1/3 |
| Hand, linear SVM | 6/40 (15.0%) | 0.108 | 5/13 | 0/13 | 1/14 | 0/3 |
| Background, 3-NN | 21/40 (52.5%) | 0.472 | 13/13 | 7/13 | 1/14 | 2/3 |
| Background, linear SVM | 14/40 (35.0%) | 0.218 | 13/13 | 0/13 | 1/14 | 1/3 |

The hand 3-NN misses all C and D frames, predicting G for almost everything.
Its source-majority predictions are G/G/G for true G/C/D. The hand SVM has
majorities D/G/G, all wrong. A constant D prediction scores 14/40 (35%), so
neither foreground head beats that accuracy baseline.

The only above-baseline score is the **background control**. It cannot be
reported as chord recognition. It warns that this small benchmark still permits
nuisance appearance to correlate with chord labels. It does not establish which
specific cue caused the correlation or whether it would persist elsewhere.

This experiment does not prove that transfer learning is generally ineffective.
It rejects this one frozen ImageNet pooled representation with these fixed
heads, crops, preprocessing, and small dataset. The model was trained for object
classification, not finger/string contacts; pooled features may discard useful
spatial detail. That is a possible explanation, not a demonstrated cause.

## Verification and evidence

- Model, protocol, and all scored video hashes verified.
- Exact sample ordering/counts and all four existing V5 controls verified.
- Input tensors checked as finite 1 by 3 by 224 by 224; output features checked
  as finite 1,280-vectors with unit norm.
- RGB channel normalization checked with a known red image. Blank versus real
  input produces distinct features.
- Model-visible hand/background input audit was inspected; no chord title,
  diagram, or label appears inside the actual hand input crops. Audit images
  and downloaded weights are retained only under ignored scratch files.
- `predictions.csv` retains every foreground/background result and old control.
  `nearest_neighbors.json` identifies the three actual training neighbors for
  every validation frame. `model_input_hashes.json` pins model-visible crops.
- `metrics.json` includes per-class confusion/F1, original-source majority,
  versions (OpenCV 5.0.0, scikit-learn 1.9.1), and the full frozen procedure.
- `hand_features.npz` and `background_features.npz` retain derived frozen
  features and train/validation indices; raw media is not included.

The benchmark contains one validation guitarist and three original validation
recordings, not 40 independent examples. The set was previously inspected for
development; no blind-test or statistical-significance claim is made.

Reproduction uses the standalone diagnostic runner saved with this experiment.
The research-only dependencies present for this run are Pillow 12.3.0 and
scikit-learn 1.9.1, in addition to the core OpenCV 5.0.0 and NumPy 2.5.4.
These optional packages were already installed locally; they are not additions
to the core application's requirements.

```sh
mkdir -p scratch/pretrained_visual
curl --fail --location https://huggingface.co/onnxmodelzoo/mobilenetv2-12/resolve/23a2a25eaaa6fcd61865414c8a1acf13dda66b7a/mobilenetv2-12.onnx --output scratch/pretrained_visual/mobilenetv2-12.onnx
.venv/bin/python results/pretrained_visual_diagnostic/run.py --output scratch/pretrained_visual_recheck
```

Choose a new output folder. The runner refuses any existing output directory
before extracting data, and refuses to overwrite its uniquely named ignored
audit image. The original procedure is always read from beside `run.py`.
An independent rerun into scratch exactly reproduced all counts, original
controls and four diagnostic heads; an overwrite attempt against the original
result directory was rejected and its artifact hashes stayed unchanged.

The runner verifies the model SHA-256 before inference. It uses only the pinned
V5 files, existing OpenCV/Pillow/scikit-learn,
and the hash-verified model under `scratch/pretrained_visual/`. It does not edit
the shared experiment runner, production model, or source protocol.
