# Guitar Chord Tab Creator

## December demo and final project

Play a 32-second guitar performance and watch its estimated six-string chord tab appear beside the video. The demo produces the full timed sheet at the end. The walkthrough shows the input crop, annotated finger positions and predicted reference shapes. The upload workspace runs in the browser, and the audience challenge comes last. [Open the performance](https://guitar-chord-tab-creator.vercel.app/#performance) · [Open the A minor challenge](https://guitar-chord-tab-creator.vercel.app/?take=take-05#challenge)

Fifteen five-chord MobileNetV2 fits ran on hosted Google Colab T4 GPUs. On the final common 30-hold test from three new guitarists, the model trained with six additional guitarists recognized **22/30 (73.3%)**. The paired-crop candidate got **20/30**, and the website got **14/30**. The strongest candidate and website each put **4/9** unsupported holds into one of the five chords. The 75% target required 23 correct, so the demo serves its nine-chord model. [Executed Colab comparison](https://colab.research.google.com/drive/1_qZj6RQ3RRZwiATxkQY1nF0cZzNwWClH#scrollTo=JeuoRQ1GooKD) · [Frozen score files](results/five_confirmation_views_2026_12_04/) · [Report, slides, video and runnable code](deliverables/README.md)

We continued from that checkpoint on hosted Colab with more guitarists. Updating its classifier scored **13/30** on the next independent set while the website scored **16/30**. Fine-tuning its later MobileNetV2 layers scored **11/30** on another fresh set while the website scored **13/30**. The earlier 73.3% result describes its own test cohort. [New Colab tests](https://colab.research.google.com/drive/1f9HCFnihgx-yMFtK1ckGoBY4MFzJhSrM#scrollTo=Sh3rhMT9vgeC) · [Classifier test](results/five_confirmation_next_2026_12_04/) · [Later-layer test](results/five_confirmation_backup_2026_12_04/)

In the earlier ten-chord study, the first candidate recognized **15/60** while the website recognized **18/60**. A later classifier and the website each recognized **12/30** on a different group of guitarists. [60-hold test](results/award_test_2026_12_03/) · [30-hold confirmation](results/award_confirmation_2026_12_03/)

### Midterm and earlier development

**Updated November 18, 2026:** [Complete research history](report/RESEARCH_LOG.md) · [Website research page](https://guitar-chord-tab-creator.vercel.app/research.html). Website control **15/27 (55.6%)**; strongest unreleased image model **17/27 (63.0%)**, on the same exposed balanced nine-chord development set. No later candidate qualified for deployment. The November 9 report/PDF and original history snapshots remain dated archives.


CIS 5810 · Group 26 · Amiel Shah, Sachith Mankala, Will Sanz

**[Open the hosted video-to-tabs demo](https://guitar-chord-tab-creator.vercel.app)** · [Deployment and verification](HOSTING.md) · [Midterm report PDF](report/midterm_review_2026_11_09.pdf)

An experimental vision-only chord recognizer. The **[uploaded-video website](WEB_APP.md)**
shows tabs synchronized with playback, supports chord corrections, and exports timed
six-string reference tablature or a printable chord sheet for **G C D A E Em Am Dm F**
(standard tuning, no capo). It does not recover exact played notes, voicings or strum rhythm.

The hosted nine-chord demo keeps the retained experimental image model and adds
an F-only detector. The latest [balanced new-source pilot](results/balanced_nine_2026_11_11/README.md)
scores **15/27 holds (55.6%)** for the unchanged website model across three new
known performers, three holds per chord; **F is 0/3**. On the then-reserved two-performer
subset, the website scored 12/18 versus 8/18 for the rejected adaptation. Those performers are now exposed development data. This small pilot
does not establish general website accuracy.

The earlier [TA edge/line comparison and nine-chord follow-up](results/ta_edges_2026_11_11/README.md)
preserves every existing chord's saved correct counts and recognizes 11/12 reserved
F holds, with only 1/2 F photographs. Canny/PiDiNet line fitting and a full-network
replacement did not pass the broad improvement checks. Review remains necessary.

The local Python eight-chord profile uses the historical image model;
the stronger C/G/D baseline is also available. See **[current project status](PROJECT_STATUS.md)**
for active demo behavior, measured model changes and remaining limits. Start the site
with `web_app.py` using the verified fresh-environment instructions in [WEB_APP.md](WEB_APP.md).
Earlier experiment notes and legacy command-line workflows follow.

The [completed GuiFiR/pretrained-joint comparison](results/guifir_grid_geometry_2026_11_09/README.md)
trains finger/string/fret relationship models on 10,064 public no-capo frames.
The raw primary reaches tutorial C5/10 but loses Will G successes; its safeguarded
combination preserves G/D and improves Will C0/13→1/13, while tutorial C stays1/10.
It fails the full promotion gate, so the RGB default remains. Complete CPU processing
takes73 ms median/80 ms p95, excluding capture/setup/smoothing. No new user recordings
were required. See the [source audit](results/public_geometry_sources_2026_11_09/README.md)
for release access, weak-label semantics and licensing.

The [joint/contact dataset follow-up](results/joint_contact_expanded_2026_11_09/README.md)
trains a 21-joint/contact U-Net with Contact4D and public guitar press labels,
then expands to 4,620 training crops. Matched monitoring joint error improves
16.44→13.80px, but contact classification still fails an always-contact baseline.
A fixed-field fallback gets tutorial C **4/10** and Will C **7/13**, while losing
G/D successes. No safe C correction passes validation; both corrections are
disabled and the current RGB model is retained. Processing p95 is 82–101ms,
excluding capture/calibration/smoothing. Complete sources, licenses, failures,
checkpoints and regression checks are included; exact string/fret contacts
and a live camera trial remain unverified.

The [trained finger/fretboard geometry experiments](results/finger_fret_progress_2026_11_08/README.md)
use 593 public annotated photos and a coordinate-only chord head. The selected
prototype improves external tutorial C from **1/10 to 5/10**, but loses G/D
successes and still gets **0/13 Will C frames**. Precise finger/string mapping
remains unreliable: strict finger-localization recall is 18/63 on the small
photo holdout. Processing p95 is 26 ms excluding capture and calibration startup.
The prototype is rejected as a replacement; defaults remain unchanged. The
[new plan](FINGER_FRETBOARD_PLAN.md), all trained variants, failures and checks
are retained. The later 21-joint/binary-contact transfer test is linked above;
the proposed guitar-specific contact-point model remains untrained.

The [C-focused pretrained transformer experiment](results/transformer_c_2026_11_08/README.md)
reviews all 47 exposed C evaluation inputs and trains DINOv2 frozen-feature heads.
It does **not improve C** and loses G/D successes (14/30 tutorial holds versus
20/30 for the current RGB model), so it is rejected. Processing is fast
(35 ms at the 95th percentile), but accuracy remains the limit. The current
model and defaults are retained; the full audit, guards and timing are included.

The [TA-guided update](results/ta_feedback_2026_11_08/README.md) adds public training data,
rotation/translation, finger relationships, fitted lines and a newly trained U-Net.
The selected RGB model reaches **20/30 tutorial holds and 25/40 Will frames**;
C remains poor (1/10 tutorial holds, 0/13 Will frames). Recorded inference runs
in about 62 ms at the 95th percentile with one decision/second. The generic-hand
U-Net fails the guitar check. All comparisons, checkpoints and opt-in runtime
are included; defaults stay unchanged and a live camera trial is still pending.

The [November 8 Hugging Face follow-up](results/hf_chords_2026_11_08/README.md)
trains frozen-feature and fine-tuned MobileNetV2 models on cleaned C/G/D images.
Fine-tuning gets **31/43 supplied dataset images (72.1%)**, but only **15/30**
existing tutorial-development holds: C improves to 9/10 while G falls to 0/10.
The new checkpoints are runnable experiments; the reference/default is retained.
Dataset person/video independence is unresolved.

The [completed supervised C/G/D pilot](results/supervised_chords_v1/README.md) uses
51 reformed training holds from four instructors and 30 development holds from
two other instructors. Initial fine-tuning gets **17/30 holds, macro F1 .452,
and 0/10 C**, below the matched frozen-backbone head (19/30, .556). No model is
promoted. The reviewed framing correction also gets **17/30, F1 .450, C 0/10**
and fails the gates. The performance target remains unmet; all exposed results
and input-review misses are preserved. See the [current TA brief](TA_CHECKIN.md)
and [full reproduction guide](results/supervised_chords_v1/REPRODUCE.md).

Read the [full model and pipeline audit](MODEL_AUDIT.md) for the current diagnosis:
source-linked appearance and correlated frames show strong source dependence and weak transfer; four
separate runtime/reproducibility bugs are fixed. The [bounded audit diagnostics](results/model_audit_diagnostics/README.md)
include source/instructor exclusions and feature-block tests. Software repairs
do not improve the recorded 42.5%/25.0% V5/V7 recognition results.

The [24-frame assignment-checkpoint comparison](results/pose_checkpoint_diagnostic/README.md)
rejects the frozen hand-pose U-Net: fingertip hits are 4/62 versus MediaPipe's
21/62, with identical manual hand fields and provisional AI references. More
output coverage does not give better joint placement. The assignment is unchanged;
no chord-accuracy improvement or default-model change is claimed.

## Earlier transfer experiments and TA package

The [third-instructor follow-up](results/online_pilot_v7/README.md) adds 36
JustinGuitar C/G/D frames with AI-reviewed intended labels and the same model and benchmark. Accuracy **falls from
42.5% to 25.0%** (macro F1 .315 to .148): C improves, D collapses, G remains zero.
The new data is retained as an experimental training revision; V5 remains the
better checkpoint. The earlier PDF/bundle below records the check-in before V7;
read that follow-up for the historical V7 outcome and the supervised pilot above
for the latest experiment.

Read the [current check-in brief and concrete next steps](TA_CHECKIN.md), or the
historical [three-page PDF](report/ta_checkin_brief.pdf) and
[runnable review bundle](report/ta_checkin_review_bundle.zip). The controlled
[tutorial-training pilot](data/online_pilot/README.md) uses C/D/G and keeps
instructors/original recordings in one split. Adding a balanced second training
instructor improves the fixed edge model from 12/40 to **17/40 (42.5%)**, macro F1
0.315. G recall is still zero; only 1/3 original recording majorities is correct.
The 40 frames are correlated development evidence from one validation guitarist.

Further tests of [detector context](results/landmark_context_diagnostic/README.md)
and [frozen pretrained features](results/pretrained_visual_diagnostic/README.md)
are rejected. A pretrained background control scores higher than its hand model,
so it is not promoted as chord recognition. Earlier [alignment](results/online_pilot_v3/README.md)
and [HOG/classifier](results/online_pilot_v6/README.md) failures remain documented.
No blind test has been scored. The newly catalogued MB instructor is reserved.

The retained [tutorial-only model](results/supervised_chords_v1/retained_v5_demo/tutorial_edges.npz)
and [rebuilt transfer demo](results/supervised_chords_v1/retained_v5_demo/tutorial_transfer_demo.mp4) run the
whole pipeline on Will's G/C/D clips, including mistakes. The montage is a runtime
illustration, not an extra accuracy result or a continuous progression.
Rebuild with `python scripts/build_online_demo.py --output scratch/new_demo`.

The [course requirements](COURSE_REQUIREMENTS.md) explain the November 20 midterm,
December 6 in-person demo, and December 10 final materials. This package is ready
for a candid progress discussion; the model needs further data and evaluation.

## Original proposal and matched-recording demo

The finalized **three-page proposal** is [report/group26_project_proposal.pdf](report/group26_project_proposal.pdf).
An editable [Word version](report/group26_project_proposal.docx) is also included.
The audio-preserving [demo video](results/recorded_demo/guitar_chord_demo.mp4) shows
predicted chords and reference tabs on third-strum clips from all five supplied
recordings. No additional footage is needed to reproduce this proposal's results.
The PDF is ready to upload; nothing has been submitted to Gradescope automatically.

Will's five recordings were cut into **15 strum segments**, with originals preserved.
[Source intervals and provenance](data/recorded_strums/README.md) identify every clip.
First strums train, second strums select edge weight, third strums are held out.
This is a **within-recording development test**, not a test on independent takes.

| Development experiment | Correct | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Original image model on sampled third strums | 6/48 | 12.5% | 0.068 |
| Retrained grayscale model | 48/48 | 100.0% | 1.000 |
| Retrained grayscale + Canny model | 48/48 | 100.0% | 1.000 |
| Control excluding the fretting hand | 48/48 | 100.0% | 1.000 |
| Retrained model on every third-strum video frame | 325/326 | 99.7% | 0.997 |

All five clip-majority predictions are correct. **The background control is also
perfect, so this does not prove hand-shape learning or accuracy on new recordings.**
The same player, scene, and pose occur across strums; frames are highly correlated.
The test has now been inspected during development. Edges add no measured benefit
on these recordings. The demo is an edited montage, not a continuous progression.

Earlier exploratory public-image results (300 train / 100 valid / 63 test):
landmarks 7.9%, direct grayscale 73.0%, grayscale+Canny 76.2%. Source-player/take
separation is unknown; exact pixels and named augmentation sources are checked.
The unfamiliar licensed blues performance remains an unsuccessful transfer case,
mostly G/unknown, and is retained in `results/real_video_demo`.

## Quick start

Use Python 3.12 and install FFmpeg. Tested locally on macOS arm64 and in GitHub CI
on Linux. The models and demo inputs are included; no training download is needed.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python predict.py data/recorded_strums/clips/D_strum3.mp4 \
  --roi .45 .20 .92 .85 --output results/my_demo
```

The default model is `models/recorded.npz`, trained only on the first strums.
Every output directory must be new. `--roi` is a fixed normalized crop: left, top,
right, bottom. One identical crop is used for all five supplied chord recordings.
It is not automatic hand/fretboard localization. Another camera position may fail.

`predict.py` exports a silent annotated video with reference tabs, `predictions.csv`,
`timeline.json`, and `reference_tabs.txt`. A trailing five-frame vote reduces jitter;
neighbor agreement is **not calibrated confidence**. Unsupported chords can still
receive a supported label; weak votes and flat images return `unknown`.
Live webcam capture and exact played voicing reconstruction are not implemented.

Reproduce the recorded-data experiment and an audio-preserving demo:

```sh
python recorded_experiment.py
python scripts/build_recorded_demo.py --output scratch/rebuilt_demo
```

The demo evaluates all third-strum frames before joining the annotated clips.
Labels are used for scoring only. The independent audio checker agrees with the
supplied labels on 7/10 one-second windows and abstains on 3; those guesses are
corroboration, not ground truth or string-tuning measurements.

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

## Recording workflow for a within-player pilot

The workflow below separates takes from one player. It does not establish
cross-instructor transfer. For that question, follow the supervised protocol's
whole-instructor grouping, reformed holds, context controls and untouched reserve.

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
For the editable Word version, run `python scripts/build_proposal_docx.py` after the PDF builder.
The final report includes measured iterations, limitations, planned duties, and AI disclosure.
No submission to Gradescope has been made.

## AI use

OpenAI Codex generated the initial implementation, tests, experiment scripts, and
proposal, helped locate external sources, and ran the recorded local checks.
For the supervised pilot, Codex and subagents selected/reviewed source holds,
implemented training and inference, recomputed evidence, ran experiments and
updated the TA documents/deck. Generated code and text were used directly; human
review of teaching labels, voicings, code and conclusions remains outstanding.
The group should review the generated code and results and retain this disclosure
in the submitted report. Will supplied the labeled recordings used in the new development test.
The original supplied animation was treated as a design
reference, not as empirical evidence or footage for model training.
