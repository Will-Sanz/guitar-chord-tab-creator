# Reproduce the supervised pilot

Run commands from the repository root. Use new output directories: extraction,
training, scoring and video export refuse to overwrite existing results. The
pre-training code/data freeze is commit `81cdb7994735b857349093cc50f6eb8ac5de2f92`.
Read `PLAN.md`, `DATA_AMENDMENT.md` and `review/data_freeze_approval.json` together:
the protocol's historical “pending” status is superseded by the separate independent
AI-review approval record, not by editing the frozen protocol after approval.

The amended dataset has 51 training holds/102 frames (Tom Godfrey 15, Hal Stead
15, Tony Valley 12, Dave Ruchpaul 9), plus 30 external-development holds/60 frames
(Jo Bywater and Megan Lesle, five holds per chord each). Two frames sample each
stable interval. The additional 40 Will frames are exposed secondary regression
evidence; their clip/strum groups are not independent reformed holds. Reformations
within each lesson remain correlated. Human label/voicing verification is pending.

## Environments

Extraction and ordinary application checks use the project's Python 3.12 `.venv`
with `requirements.txt` (OpenCV 5.0.0.93, NumPy 2.5.4, Pillow 12.3.0). FFmpeg is
needed by the montage builder. On a fresh authorized clone:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B -m unittest discover -s tests -v
```

The measured training environment is Python 3.10.12, PyTorch 2.14.1,
torchvision 0.29.2, NumPy 2.2.6, Pillow 12.3.0 and opencv-python 5.0.0.93,
on local CPU with four threads. On this workstation its existing interpreter is
`/opt/anaconda3/envs/cis581-p2/bin/python`. Only that installed interpreter and
packages are used; the classifier does **not** import assignment helpers, load
its checkpoint, execute notebook cells or alter its environment. Always use `-B`.

For another machine, create a project-local environment instead of modifying the
assignment environment. Matching pinned wheels must be available for that platform:

```sh
python3.10 -m venv scratch/torch_env
scratch/torch_env/bin/python -m pip install \
  torch==2.14.1 torchvision==0.29.2 numpy==2.2.6 \
  Pillow==12.3.0 opencv-python==5.0.0.93
scratch/torch_env/bin/python -B -m unittest discover -s tests -p 'test_supervised_model.py' -v
```

This fresh-environment installation recipe was not run locally. Do not silently
substitute unavailable versions and claim byte-identical reproduction. The separate
CPU CI job establishes compatibility with its recorded versions; numerical training
can differ across platforms/versions despite deterministic algorithms and fixed seeds.
In commands below, set `TRAIN_PY` to the existing interpreter or the new local one:

```sh
TRAIN_PY=/opt/anaconda3/envs/cis581-p2/bin/python
```

## Restore sources without redistributing them

The six admitted original recordings are mapped below. Full byte hashes, precise
hold/release timestamps, setup IDs, label evidence, crops and uncertainties are in
`protocol.json`; exact frame/input hashes and source paths are in `manifest.json`
and `extraction.json`. `source_acquisition*.json` also preserves rejected leads.

| Split | Instructor | Canonical original / downloaded format |
|---|---|---|
| Train | Tom Godfrey | [h-Riif23Q1M](https://www.youtube.com/watch?v=h-Riif23Q1M), 605 |
| Train | Hal Stead / Quail Studios | [oY8i39b14SE](https://www.youtube.com/watch?v=oY8i39b14SE), 605 |
| Train | Tony Valley / M-Pact TV | [Archive item](https://archive.org/details/Guitar_Lessons_with_Tony_Valley_-_3_More_Chords_Strumming), original MP4 |
| Train | Dave Ruchpaul / Dave's Guitar From Scratch | [hNZ_nf7xSfI](https://www.youtube.com/watch?v=hNZ_nf7xSfI), 605 |
| External development | Jo Bywater | [q1ymRFG8tOs](https://www.youtube.com/watch?v=q1ymRFG8tOs), 397 |
| External development | Megan Lesle | [0WDpX60wC9Y](https://www.youtube.com/watch?v=0WDpX60wC9Y), 605 |

Public acquisition used yt-dlp 2026.10.26 and Node, without cookies, account access
or DRM bypass. Existing source files should be reused. For a fresh clone, install
that downloader in the project environment and use the pinned format IDs:

```sh
.venv/bin/python -m pip install 'yt-dlp[default]==2026.10.26'
mkdir -p scratch/supervised_sources data/online_pilot/videos
for source_id in h-Riif23Q1M oY8i39b14SE hNZ_nf7xSfI 0WDpX60wC9Y; do
  .venv/bin/python -B -m yt_dlp --no-playlist --no-overwrites --js-runtimes node \
    -f 605 -o 'scratch/supervised_sources/%(id)s.%(ext)s' \
    "https://www.youtube.com/watch?v=$source_id"
done
.venv/bin/python -B -m yt_dlp --no-playlist --no-overwrites --js-runtimes node \
  -f 397 -o 'scratch/supervised_sources/%(id)s.%(ext)s' \
  'https://www.youtube.com/watch?v=q1ymRFG8tOs'
curl --fail --location --output \
  data/online_pilot/videos/Guitar_Lessons_with_Tony_Valley_-_3_More_Chords_Strumming.mp4 \
  'https://archive.org/download/Guitar_Lessons_with_Tony_Valley_-_3_More_Chords_Strumming/Guitar_Lessons_with_Tony_Valley_-_3_More_Chords_Strumming.mp4'
```

Run that download block only when those target files are absent. Node must be on
PATH; this workstation originally used `/opt/homebrew/bin/node`. YouTube may remove
formats or re-encode media. A hash mismatch is a changed dataset requiring a new
manifest and independent source/input review, not permission to suppress checking.
There is no verified media reuse grant: keep videos, captions, crops and raw metadata
local/ignored. Do not publish them or signed stream URLs. MB and GuiFiR reserved
validation/test material are not needed. The tracked Will clips provide the secondary
regression/demo inputs.

## Extract, fit, then expose external scores separately

```sh
.venv/bin/python -B supervised_prepare.py \
  --protocol results/supervised_chords_v1/protocol.json \
  --secondary --output scratch/reproduction_data
```

This validates source hashes, shared setup crops, disjoint context fields and frame
identities. Compare the new manifest and model-visible hashes with `extraction.json`
and `manifest.json` before training. The original ignored arrays are
`scratch/supervised_data_v1/inputs.npz`; SHA256 is
`1cfb04a2f56ad16e36b2d265cc403e9108efb090d9a01352264fa080157370b7`.
The original manifest SHA256 is
`00cf0a3657b173badba6ed1b145149ece0443af7524ef069e691882b1aeb5466`.

Download the official torchvision MobileNetV2 ImageNet1K_V1 initialization into
ignored scratch if absent. Its expected SHA256 is
`b03531047ffacf1e2488318dcd2aba1126cde36e3bfe1aa5cb07700aeeee9889`.

```sh
mkdir -p scratch/supervised_models
curl --fail --location --output scratch/supervised_models/mobilenet_v2-b0353104.pth \
  'https://download.pytorch.org/models/mobilenet_v2-b0353104.pth'
"$TRAIN_PY" -B supervised_train.py fit \
  --inputs scratch/reproduction_data/inputs.npz \
  --manifest scratch/reproduction_data/manifest.json \
  --weights scratch/supervised_models/mobilenet_v2-b0353104.pth \
  --weights-sha256 b03531047ffacf1e2488318dcd2aba1126cde36e3bfe1aa5cb07700aeeee9889 \
  --seed 581 --output scratch/reproduction_fit
```

`fit` uses only training frames for forward passes, mandatory leave-one-instructor-out
selection and all-four-instructor refitting. It retains each candidate epoch's pooled
validation predictions, losses and selected budgets. Frozen checkpoints are selected
from 10/20/30 head epochs; final-block fine-tuning from 5/10/15 further epochs.
The same capacity and selection apply to hand and context. BatchNorm statistics
remain pretrained. Exact weights equalize instructor, chord, hold, then frame.

Only after selection/refitting finishes, score identical held-out inputs:

```sh
"$TRAIN_PY" -B supervised_train.py score --fit scratch/reproduction_fit \
  --inputs scratch/reproduction_data/inputs.npz --manifest scratch/reproduction_data/manifest.json \
  --split external --output scratch/reproduction_external
"$TRAIN_PY" -B supervised_train.py score --fit scratch/reproduction_fit \
  --inputs scratch/reproduction_data/inputs.npz --manifest scratch/reproduction_data/manifest.json \
  --split secondary --output scratch/reproduction_secondary
```

Both score runs include frozen and fine-tuned hand/context networks, matched-data
appearance hand/context 3-NN, and constant C/G/D controls. Neural holds average frame
probabilities; 3-NN holds majority-vote frame labels; ties use C,G,D order. No smoothing
or score threshold enters these comparisons. Use frame metrics for the old 40-frame
regression. External scores become exposed development when opened; they are never a
fresh test again. See `PLAN.md` for unchanged promotion gates and confirmation policy.

A completed fit writes `artifacts.json` with all four checkpoint hashes, plus
`run_metadata.json` with initial-weight, input, manifest, code and package identities.
Scoring verifies those identities and saves every frame probability/label. To replicate
seed 582 **only when the preregistered confirmation condition applies**, use the same
fit command with `--seed 582 --budgets scratch/reproduction_fit/selection.json` and a
new output directory; this reuses initial selected budgets for every neural arm.

## Run the existing product path

The retained tutorial V5 and original five-class default remain separate models.
This permitted known-input demo exports predictions, a timeline, reference fingerings
and annotated video using the already committed V5 model:

```sh
.venv/bin/python -B predict.py data/recorded_strums/clips/D_strum3.mp4 \
  --model results/online_transfer_demo/tutorial_edges.npz \
  --roi .45 .10 .83 .73 --window 1 --min-vote 0 \
  --output scratch/reproduction_v5_demo
```

To rebuild the full audio-preserving V5 montage and revalidate its training export,
run `scripts/build_online_demo.py --output scratch/reproduction_v5_montage` after
restoring the older V5 tutorial source videos in `data/online_pilot/protocol_v5.json`;
that builder needs the ignored training sources, unlike direct inference above.

Once the supervised fit exists, exercise its optional runtime path explicitly:

```sh
"$TRAIN_PY" -B predict.py data/recorded_strums/clips/D_strum3.mp4 \
  --model scratch/reproduction_fit/hand_finetuned.pt \
  --roi .45 .10 .83 .73 --window 1 --min-vote 0 \
  --output scratch/reproduction_neural_demo
```

The neural display/CSV names max-softmax as uncalibrated; it does not call it neighbor
agreement. `--window 1 --min-vote 0` avoids temporal filtering/thresholding for this
runtime comparison; ordinary video mode can still reject spatially flat input.
A known-input video proves execution, not generalization. Stored fingerings are
reference examples, not recovered sounded notes. Audio restored by the legacy montage
builder is playback only and never enters the vision classifier.
