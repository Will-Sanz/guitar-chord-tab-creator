# Guitar Chord Tab Creator

CIS 5810 · Group 26 · Amiel Shah, Sachith Mankala, Will Sanz

An experimental vision-only chord recognizer with a separate audio tuning diagnostic.
It reads real guitar video and exports an annotated MP4, a timestamped chord sequence,
and **reference fingerings** for G, C, D, Em, and Am (standard tuning, no capo).
It does not recover the exact notes or voicing played.

## Current result — read before using the demo

| Experiment | Image accuracy | Macro F1 |
|---|---:|---:|
| Original MediaPipe landmarks + 3-NN | 7.9% | 0.136 |
| Direct normalized grayscale + 3-NN | 73.0% | 0.731 |
| Grayscale + Canny edges + 3-NN | 76.2% | 0.764 |

These are **exploratory results on 63 labeled photographs**, with 300 training and
100 validation images. The supplied split has no verified player/take separation;
near-duplicates and background shortcuts remain possible. Exact pixel copies and
shared Roboflow source names are checked across splits. No such overlap was found
in the selected subset. The test split was inspected during development and is not
a fresh blind evaluation. Adding edges changes 46/63 correct to 48/63; this small
change is not evidence of a statistically established gain.

The 20-second real performance clip is a **runtime demonstration, not successful
transcription evidence**. The unfamiliar performance mostly produces G/unknown;
no human-verified chord annotations exist for it. A separate audio comparison is
saved in `results/audio_crosscheck.json`. Do not describe its guesses as ground truth.
**We still need group-recorded, labeled takes to validate useful video recognition.**

## Quick start

Use Python 3.12 (tested on macOS arm64). Install FFmpeg for audio/video conversion.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python predict.py data/videos/bernd_voss_blues_excerpt.mp4 \
  --roi .53 .02 .99 .55 --output results/my_demo
```

A trained image model and the licensed real-video excerpt are included. Each video
output directory must be new, to avoid overwriting results. `--roi` is a fixed,
normalized crop `left top right bottom` containing the fretting hand and fretboard;
it must match training framing. The green box displays that manual crop, not an
automatically detected fretboard. Camera motion or another player may break it.

Open `results/my_demo/annotated.mp4`, `predictions.csv`, `timeline.json`, and
`reference_tabs.txt`. The video has a five-frame causal vote filter. Neighbor
agreement is a vote fraction, **not calibrated confidence**. Unsupported chords
can still be assigned a supported label. Flat images and insufficient vote
agreement return `unknown`. Output video is silent, at nominal source frame rate;
CSV retains decoder timestamps. Live webcam capture has not been implemented.

## Reproduce the proposal experiments

```sh
python scripts/download_data.py
python scripts/download_model.py
python experiment.py
python appearance_experiment.py
```

The first command downloads a deterministic, pinned subset; raw images are not
committed. The MediaPipe asset is versioned and SHA-256 checked. Image results,
per-image predictions, and the original feature cache are under `results/`.
The baseline reports missing hand detections as errors, not discarded examples.
The appearance iteration selects edge weight from 0.25, 0.5, 1, 2 using validation
macro F1; it uses fixed k=3. No chord labels or audio are inputs to video inference.
See [data provenance](data/SOURCES.md) and [course connections](COURSE_CONNECTIONS.md).

## Train on your own real recordings

1. Record **three separate takes per chord**, 5–10 seconds each. Release and reform
   the shape between takes. Keep the fretting hand visible and camera fixed. More
   players, takes, and views are needed for meaningful generalization tests.
2. Reserve one take per chord for each of train / valid / test. Choose stable
   intervals after the fingers settle. Do not cut one recording into different splits.
3. Copy `data/clips.example.csv` to your own CSV and fill in actual paths, labels,
   split, start seconds, and end seconds. Paths are relative to your current directory.
4. Extract the same hand/fretboard crop used at inference, then train:

```sh
python prepare_clips.py data/my_clips.csv --roi .5 0 1 .6 --output scratch/my_frames
python appearance_experiment.py --manifest scratch/my_frames/manifest.json \
  --results results/my_experiment --model models/my_chords.npz
python predict.py data/my_progression.mp4 --model models/my_chords.npz \
  --roi .5 0 1 .6 --output results/my_progression
```

The crop numbers above are examples: adjust to your actual footage. Extraction
samples at 2 fps. The tool rejects reused paths and byte-identical video copies;
label correctness, recut duplicate takes, and player identity still need human review.
The first pilot does not measure occlusion robustness, sequence accuracy, or switch
latency. Record labeled chord progressions and visibility labels for those next.

## Tuning check and independent audio evidence

```sh
python audio_check.py tune my_open_A_string.wav --string A2 --output results/tuning_A2.json
python audio_check.py chords data/audio/bernd_voss_blues_excerpt.wav \
  --visual-csv results/real_video_demo/predictions.csv --output results/my_audio_check.json
```

The tuner uses librosa's pYIN, returning pitch, cents sharp/flat, and stability.
Pluck **one selected open string** and mute the rest; choices are E2 A2 D3 G3 B3 E4,
referenced to A4=440 Hz. It is not a polyphonic six-string tuner and cannot reliably
judge tuning while chords are played. An incorrect selected string, strong harmonics,
noise, and octave errors remain limitations. Synthetic tests cover all six strings,
±25 cents, and silence. All six notes in a public-domain isolated-note tuning
reference also pass (see `results/isolated_reference_tuning.json`); testing against
a calibrated instrument and your own raw recordings is still needed.

The chord checker compares STFT pitch-class features with 36 major, minor, and
seventh templates. It permits chord names outside our five visual classes. It flags
ambiguous windows and can compare a time-aligned visual CSV. **Agreement does not
prove correctness**, and disagreement does not identify which method is wrong.
This audio processing is supplementary and outside the verified course material.

## Collaboration and proposal

Both collaborators were invited with write access. Accept the GitHub invitation,
clone the repository, make changes on a branch, and open a pull request.
Proposed division: Amiel — recordings/labels; Sachith — features/classifier;
Will — evaluation, integration, report. This is a proposed plan, not a claim of
completed individual contributions.

The proposal PDF and its reproducible generator are under `report/` and `scripts/`.
To regenerate, install `requirements-report.txt` and run `python scripts/build_proposal.py`.
Review the draft's claims, proposed duties, and current deadline before submitting.
No submission to Gradescope has been made.

## AI use

OpenAI Codex generated the initial implementation, tests, experiment scripts, and
proposal draft, helped locate external sources, and ran the recorded local checks.
The group should review the generated code and results and retain this disclosure
in the submitted report. The original supplied animation was treated as a design
reference, not as empirical evidence or footage for model training.
