# Hugging Face C/G/D model trained — November 8, 2026

Trained compatible MobileNetV2 frozen-feature and fine-tuned checkpoints on the cleaned C/G/D subset of [dduka/guitar-chords](https://huggingface.co/datasets/dduka/guitar-chords). The fine-tuned model gets **31/43 images (72.1%), macro F1 .718** on the supplied test split. On the existing Jo/Megan development set it gets **15/30 holds, F1 .417: C9/10, G0/10, D6/10**. Training completed successfully; reliable three-class video recognition remains unmet. No default/reference replacement.

C recognition improves on the two tutorial instructors compared with the earlier fine-tuned pilot (0/10→9/10), but G regresses (7/10→0/10) and D drops (10/10→6/10). On Will’s C third-strum clip, all 61 frames are still labeled D. These are descriptive development comparisons with different training data/selection protocols; they do not establish an isolated causal effect or a fresh independent test gain.

## What this dataset provides

- Same pinned dataset revision as the original project image baseline: 4781653699f22293e7ee6109871565595737b1a5. The older model used a small deterministic subset; this run uses all available C/G/D files before cleaning.
- Class-folder images only. The supplied repository contains no bounding boxes, finger coordinates, string/fret/contact relationships, or reliable person/video IDs. This trains image classification, not explicit finger-to-fret geometry.
- Raw C/G/D: 400 train, 90 valid, 43 test (533 images). Whole supplied images are aspect-fit/padded to 224 pixels using the exact shared training/inference normalization; no hand boxes are invented.
- Cleaned: 193 train (C130/G31/D32), 87 valid (29/class), 43 supplied test (C14/G14/D15). All eligible frozen inputs are scored; no rejection/smoothing enters metrics.
- Pre-fit AI visual review excludes 30 files belonging to 12 named sources with instructional text/diagrams. A further 180 duplicate named-source/decoded/model-visible inputs are removed, with test then valid priority. Contradictory identical-input labels fail preparation.
- One hundred closely spaced C frames share one conservative capture-date training-weight group. Training has 94 named/capture groups (31 C / 31 G / 32 D); these are NOT 94 independent performances or people. Loss gives each class equal total weight and each group equal weight within its class.
- Rotated/colored derivatives and shared wall/wardrobe scenes are visibly present across supplied splits. Exact/named-source filtering does not prove video/player independence or remove every near duplicate. The official test was already exposed during earlier project development. Do not present 72.1% as unseen-guitarist accuracy.
- Teaching/folder labels and hidden finger contacts have not been human/acoustically verified. Raw images remain ignored/local and are not redistributed. Aggregate card lacks a single per-item license map; see [existing source attribution](../../data/SOURCES.md).

## Results on the supplied image split

| Method | Correct /43 | Accuracy | Macro F1 | C /14 | G /14 | D /15 |
|---|---:|---:|---:|---:|---:|---:|
|frozen|28|65.1%|0.641|12|6|10|
|finetuned|31|72.1%|0.718|12|8|11|
|appearance|28|65.1%|0.640|12|6|10|
|constant_C|14|32.6%|0.164|14|0|0|
|constant_G|14|32.6%|0.164|0|14|0|
|constant_D|15|34.9%|0.172|0|0|15|

## Existing two-instructor development set

Exact same corrected 60 hand inputs/30 holds from the earlier pilot. Two frame probabilities average per hold; appearance uses one-hot frame votes and C/G/D tie order. HF training person overlap with these public instructors cannot be fully ruled out. Full supplied HF images also differ in framing from these tight hand fields. This is exposed transfer development evidence.

| Method | Correct /30 holds | Macro F1 | C /10 | G /10 | D /10 |
|---|---:|---:|---:|---:|---:|
|frozen|17|0.468|10|0|7|
|finetuned|15|0.417|9|0|6|
|appearance|9|0.276|5|1|3|
|constant_C|10|0.167|10|0|0|
|constant_G|10|0.167|0|10|0|
|constant_D|10|0.167|0|0|10|

| Neural method | Instructor | Correct /15 | Macro F1 | C /5 | G /5 | D /5 |
|---|---|---:|---:|---:|---:|---:|
|frozen|jo_bywater|9|0.489|5|0|4|
|frozen|megan_lesle|8|0.446|5|0|3|
|finetuned|jo_bywater|6|0.287|5|0|1|
|finetuned|megan_lesle|9|0.494|4|0|5|

All ten G holds are misclassified by both neural candidates. The old class-coverage gates fail; dataset/source uncertainty and exposed development further prevent any promotion claim. No extra seed, architecture or post-result tuning was attempted. No safe hand-free context field can be assumed for these HF images without box annotations, so this experiment does not claim a successful context-control superiority test.

## Secondary Will benchmark and runtime

| Method | Correct /40 frames | Macro F1 | C /13 | G /13 | D /14 |
|---|---:|---:|---:|---:|---:|
|frozen|17|0.327|4|0|13|
|finetuned|14|0.187|0|0|14|
|appearance|13|0.349|1|8|4|
|constant_C|13|0.164|13|0|0|
|constant_G|13|0.164|0|13|0|
|constant_D|14|0.173|0|0|14|

The frozen HF model ties V5’s historical 17/40 accuracy with a different error distribution; it is not an overall replacement decision. Both new models still recognize zero G on these correlated frames. No new independent trial is added.

Actual fine-tuned predict.py exports were fully decoded:

| Known clip | Exported frames | Predictions |
|---|---:|---|
|G third strum|60|{'D': 57, 'C': 3}|
|C third strum|61|{'D': 61}|
|D third strum|74|{'D': 74}|

All 195 frames decode and agree with prediction CSVs and the fitted checkpoint hash. Videos are silent and unsmoothed; scores are explicitly uncalibrated max-softmax. In particular, the all-D C clip is a retained failure. Reference fingerings are examples, not inferred exact sounded voicings.

## Training and verification

- Seed 581; existing official MobileNetV2 V1 weights SHA256 b03531047ffacf1e2488318dcd2aba1126cde36e3bfe1aa5cb07700aeeee9889. Same architecture/preprocessing/safe checkpoint format and runtime as the prior neural experiment.
- Frozen head selected 30 epochs from 10/20/30; fine-tuning selected 15 from 5/10/15. Selection uses valid macro F1 only; earlier ties. Selected validation F1 .7215→.7634. Test/external pixels never enter fit forward passes.
- Fitting took 379.50 seconds (6.33 minutes), deterministic CPU/four threads, batch 16. AdamW head .001/backbone .0001, weight decay .0001, features[14:] adapted, BatchNorm fixed. No additional augmentation; supplied images already contain augmentations.
- Four new targeted tests pass, including an actual tiny fit/score/load plus test-forward isolation, deduplication priority, capture grouping, conflict rejection and data-identity validation. Ordinary suite 64 tests passes with four optional Torch skips; separate CI runs old eight Torch checks and all four new checks.
- [recompute_metrics.py](recompute_metrics.py) independently implements confusion/F1 calculations without importing project scorers; all six methods’ image/hold/per-instructor metrics and all validation epoch selections match saved rows. This is a separate implementation check, not independent human annotation.
- The assignment task baseline and after-inventory match all 25,221 paths/sizes/mtimes and six critical SHA256 hashes. No assignment notebook cells, helpers or checkpoints were executed/imported, and no packages were installed or changed. Existing installed Python is used with -B.
- V5, original five-class default, earlier evidence, MB reserve and GuiFiR evaluation assets are unchanged. New trained models are opt-in. Current slide content was not modified by this training task.

## Reproduce and use

Run from the repository root. Raw image paths are under ignored data/images/. Download only missing files from the pinned source and verify every byte hash; do not run the older subset downloader over the original manifest. This restores the exact files without installing Hugging Face libraries:

```sh
.venv/bin/python -B - <<'PYDOWNLOAD'
import hashlib,json,urllib.request
from pathlib import Path
from urllib.parse import quote
rows=json.loads(Path('results/hf_chords_2026_11_08/download_manifest.json').read_text())
rev='4781653699f22293e7ee6109871565595737b1a5'
for r in rows:
 p=Path(r['path']);p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists():
  url='https://huggingface.co/datasets/dduka/guitar-chords/resolve/'+rev+'/'+quote(r['remote'])
  with urllib.request.urlopen(url,timeout=60) as response:p.write_bytes(response.read())
 assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
PYDOWNLOAD

.venv/bin/python -B hf_chords_experiment.py prepare \
  --manifest results/hf_chords_2026_11_08/download_manifest.json \
  --exclude-sources results/hf_chords_2026_11_08/exclude_sources.json \
  --output scratch/reproduced_hf_data

TRAIN_PY=/opt/anaconda3/envs/cis581-p2/bin/python
"$TRAIN_PY" -B hf_chords_experiment.py fit --data scratch/reproduced_hf_data \
  --weights scratch/supervised_models/mobilenet_v2-b0353104.pth \
  --weights-sha256 b03531047ffacf1e2488318dcd2aba1126cde36e3bfe1aa5cb07700aeeee9889 \
  --output scratch/reproduced_hf_fit

"$TRAIN_PY" -B hf_chords_experiment.py score --data scratch/reproduced_hf_data \
  --fit scratch/reproduced_hf_fit --output scratch/reproduced_hf_test

"$TRAIN_PY" -B predict.py data/recorded_strums/clips/C_strum3.mp4 \
  --model results/hf_chords_2026_11_08/fit/finetuned.pt \
  --roi .45 .10 .83 .73 --window 1 --min-vote 0 --output scratch/hf_prediction
```

Use new output directories. The equivalent frozen checkpoint is fit/frozen.pt. Direct inference needs the fitted checkpoint and Torch/torchvision, not the training photographs or initial weights. [Prior environment/official-weight setup](../supervised_chords_v1/REPRODUCE.md) supplies measured versions and initial-weight download; its fresh-install recipe remains untested locally. Current environment and model/data/code hashes are saved here.

Original measured data arrays: scratch/hf_chords_20261108/prepared_v2. Existing transfer scores use scratch/supervised_data_crop_v1 with --external and --split external or secondary; these inputs are reconstructed by the earlier pilot’s documented extraction process. All source hashes and every removal are in data_audit.json / download_manifest.json.

Codex prepared the data, visually screened overlays, implemented the runner/tests, executed training/evaluation and drafted this report. Folder labels and exact finger contacts remain provisional; raw images are not redistributed.
