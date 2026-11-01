# TA check-in: Guitar Chord Tab Creator

Group 26: Amiel Shah, Sachith Mankala, Will Sanz. Evidence reviewed November 1, 2026.

**Follow-up completed:** [V7](results/online_pilot_v7/README.md) adds the audited
JustinGuitar instructor with fixed settings and the same benchmark. It regresses
from 17/40 to 10/40 (42.5% to 25.0%, macro F1 .315 to .148). C rises 3/13 to 10/13,
D falls 14/14 to 0/14, and G stays 0/13. Keep V5 as the better checkpoint. This
fulfills the instructor-addition experiment proposed below; the original PDF and
bundle remain historical snapshots before V7. New predictions, source influence
and independent integrity checks are in the linked follow-up.

## What we are bringing

A working video-to-chord prototype, a source-separated development benchmark,
reproducible comparisons that include failures and controls, and a narrower
G/C/D product scope. The model is **not yet a reliable general-purpose chord
recognizer**. This is a progress check-in, not a claim that the final product is
finished. No course submission or TA contact has been made automatically.

The current tutorial-trained visual reference achieves 17/40 frames (42.5%),
macro F1 .315, on Will's development clips. It recognizes 0/13 G, 3/13 C and 14/14 D;
only 1/3 original recording majorities is correct. The constant-D control gets
14/40 (35%). Do not describe 42.5% as success on all three chords.

## Explain our process in two minutes

1. Our initial near-perfect demonstration reused different strums from the same
   recordings. A background-only control also scored perfectly, so those results
   did not establish that the model learned chord shapes.
2. We reset the experiment around transfer: tutorials train, Will's recordings
   validate, and an instructor/original source never crosses those splits.
   We narrowed to G/C/D because complete, visibly labeled examples were available.
3. We fixed the frame timestamps, crops per instructor, classifier and metrics.
   Each experiment recorded its hypothesis/settings before scoring. Missed
   detections count as errors; labels and unsupported cases are not discarded.
4. Adding balanced examples from a second instructor improved the same edge
   model from 12/40 to 17/40. The gain was entirely D. That was a limited measured
   improvement, not a solution to G/C transfer.
5. We tested manual alignment, gradient features, a fixed linear classifier,
   detector context and a frozen pretrained image encoder. They failed to solve
   transfer. A stronger background result exposed another shortcut; we rejected
   it instead of presenting it as chord recognition.
6. We therefore prioritize verified examples with varied views and independent
   people before more model tuning. We can demonstrate the full pipeline now,
   including its mistakes, and explain exactly what evidence is still missing.

## Fixed benchmark and label provenance

V5 contains 72 training frames: two instructors, 24 frames per chord, drawn from
four original tutorial files. The 40 development frames come from nine strum
segments of three Will originals (one player), with 13 G, 13 C, 14 D. Adjacent frames
and repeated strums are correlated;40 frames are not 40 independent trials.

Every source is pinned by SHA256. Instructor, original source and file path are
kept in one split. The same text-free crop is used across all chords from each
instructor. Exact decoded frame copies across splits are rejected; this is not
a universal near-duplicate or recut-video detector. Tutorials use explicit visual
teaching labels and held-shape review; Will labels come from supplied filenames.
AI agents reviewed the source crops. Independent human review of the labels and
exact fingerings remains outstanding. Audio guesses never supplied ground truth.

One Phil interval failed its label audit. That entire V4 run is invalidated and
excluded from performance comparisons. We retained the audit trail.

## Results and decisions

All rows below retain the same 40 development timestamps. Training is 36 frames
for V2/V3 and 72 for V5 and later. No smoothing is used in these comparisons.

| Experiment | Correct | Macro F1 | Decision |
| --- | ---: | ---: | --- |
| V2 grayscale + edges, Andy only |12/40|.265| Source-separated reference |
| V3 same features, manual fretboard warp |1/40|.026| Reject this fixed geometry/FOV/resampling setup |
| V5 same model, balanced second instructor |17/40|.315| Keep as current visual reference; G still fails |
| V6 HOG +3-NN |3/40|.050| Reject |
| Fixed HOG + linear SVM |14/40|.183| Reject; only D recognized, matches constant-D accuracy |
| Full-frame / padded hand detection +3-NN |0/40 each|.000| Reject;37/40 and40/40 missing detections respectively |
| Frozen MobileNetV2 +3-NN / linear SVM |12/40 /6/40|.154 /.108| Reject; background3-NN is higher at21/40 |

The original cropped landmark setup has no C training detections, so its
classification score was skipped rather than fitting an incomplete model.
Wider context improves training detections but does not transfer to Will. Some
apparent full-frame detections on Will are anatomically implausible thumb clusters.
This rejects the tested configurations, not every possible landmark approach.

Separately, the unchanged audio template checker gets 20/40 timestamps correct
and abstains on 20 (macro F1 .621). Its one-second windows share evidence and use
lookahead. It is not a visual improvement, a fusion result, a transition test or
a ground-truth labeling method. It supports a possible future audio-assisted
direction if the TA agrees that the project still has sufficient CV depth.

## Runnable demonstration and evidence

The current tutorial-only model and an edited G/C/D third-strum montage are in
`results/online_transfer_demo/`. Only tutorial training features enter the model;
Will footage supplies demonstration inputs. Its 195 frames show runtime behavior,
not an additional benchmark or continuous chord transitions. G is first and is
incorrectly predicted as C; the video does not hide this failure. Audio is restored
for playback but never fed to the visual classifier. Stored tabs are reference
fingerings, not recovered played notes. The legacy default model is preserved.

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/build_online_demo.py --output scratch/rebuilt_online_demo
.venv/bin/python predict.py data/recorded_strums/clips/D_strum3.mp4 \
  --model results/online_transfer_demo/tutorial_edges.npz \
  --roi .45 .10 .83 .73 --window 1 --min-vote 0 --output scratch/new_prediction
```

The pipeline exports annotated video, timestamped predictions, a chord timeline
and reference fingerings. The loader and display now honor the model's actual
supported vocabulary; three-class and original five-class paths are tested.

Detailed evidence: `results/online_pilot_v6/`, `results/landmark_context_diagnostic/`,
`results/pretrained_visual_diagnostic/`, `results/audio_reference_diagnostic/`.
Each includes a frozen procedure, predictions/coverage and reproduction script.
All 39 automated tests pass; the model export also asserts exact V5 results and
training-only rows. Full recognition quality on unseen people is not established.

## Concrete work after this check-in

The next acquisition is now concrete: the official
[GuiFiR dataset](https://github.com/kmu-ee-ailab/guifir_dataset) archive has been
downloaded locally (about 734 MiB), but has **not** been used to train or score any
model in this brief. It provides guitar clips, per-string tablature and hand/neck
boxes. Its actual source-link/time mapping CSVs contain placeholder rows, so we
cannot claim its official splits are independent by original video or instructor.
Training labels may be pseudo ground truth. The access audit found that
24,056/29,051 training rows describe a single played string; `20` means not
played, not necessarily a muted or unfretted string in the held shape. String
order is undocumented and the literal no-capo G/C/D reference arrays were absent
in both possible orders. These are **not ready-made held-chord labels**. See
`data/online_pilot/new_sources/guifir_access.json` for the pinned archive and audit.
Preserve the author's research/education terms; do not mirror the archive.

First inspect at most ten training clips for independent visible chord labels or
diagrams and usable views. Confirm string/annotation meaning and source groups;
if held-chord labels cannot be established, use a new explicitly labeled tutorial
instructor instead and retain GuiFiR only as a geometry-data lead. No chord
training run should proceed from the note arrays alone.

After a candidate passes that audit, the next bounded comparison is to add a balanced, visually audited, train-only
G/C/D subset with confirmed label semantics, cap contributions per source group,
and keep the current edge features, 3-NN and all 40 Will development timestamps.
Record crop/localization changes explicitly. Treat uncertain identity groups
conservatively and do not use the dataset's validation/test assets as a new blind
score until their source grouping is resolved. Keep MB unscored. This is a planned
experiment, not an unreported improvement in the table above.

The more direct held-chord acquisition candidate is one named instructor's
official JustinGuitar [C](https://www.justinguitar.com/guitar-lessons/the-c-chord-bc-132),
[G](https://www.justinguitar.com/guitar-lessons/the-g-chord-bc-131) and
[D](https://www.justinguitar.com/guitar-lessons/the-d-chord-bc-111) lessons.
Review stable intervals and a shared text-free crop before including any frame.
These are candidate lessons, not already audited training data. Prefer this route
for the next chord-data comparison; retain GuiFiR as a geometry lead unless its
held-chord labels can be independently established.

| By | Work and decision rule |
| --- | --- |
| November 4 | Group reviews all training/development interval labels and representative exact fingerings. Keep ambiguous/transitional intervals out before scoring. Confirm actual member responsibilities. |
| November 8 | Add complete G/C/D training instructors with different hand/camera views, balanced per instructor/class. Add another development instructor. Keep the newly catalogued MB instructor unscored as a reserved source; seek another independent reserved instructor. Compare the fixed edge model before changing classifier settings. |
| November 12 | If data improves all-class recall beyond constant/background controls, test one justified representation/fine-tuning change. Otherwise bring visibility examples to the TA and choose between a clearer recording condition and explicit audio assistance. Do not tune another grid on the40 frames. |
| November 16 | Record/evaluate a labeled continuous progression: duration-weighted chord accuracy, unknown coverage and transition timing. Freeze the midterm pipeline and draft report with failure cases, team duties and AI disclosure. |
| November 20 | Submit the required midterm PDF and complete the TA check-in that week. Check current course announcements before submission. |
| After midterm | Perform at least three further evidence-based iterations; reserve genuinely new people/sources for final evaluation. Prepare the five-minute in-person December 6 demo and December 10 report/code/demo-video package. |

For the next fixed-data comparison, use macro F1 plus per-class recall as primary
development criteria. A higher headline accuracy from one recognized chord is
insufficient. Before claiming broad usefulness, require results on multiple
independent instructors, all three classes, background/constant controls, and
unsupported/quiet/transition cases. The course does not prescribe a numeric
accuracy target; these are our evaluation choices.

Suggested work streams: data/labels, features/models, evaluation/integration.
These are proposed responsibilities, not a claim that named members performed
the automated work. The group must confirm ownership and review the evidence.

## Questions for the TA

- Is a carefully evaluated G/C/D video-to-chord tool with reference fingerings an
  appropriate narrowed Option1 product, given the original broader proposal?
- Does the report explain enough about what each rejected change taught us,
  and what further evidence would make our next iteration convincing?
- If view/occlusion remains the main limitation, should we constrain recording
  conditions or evaluate an audio-assisted system while retaining a meaningful
  and separately evaluated CV component?

## Course alignment, attribution and AI use

[Official instructions](https://edstem.org/us/courses/102667/discussion/8297514)
and [iteration clarification](https://edstem.org/us/courses/102667/discussion/8436785)
require measured design changes, an end-to-end product, and baseline/iteration
evidence. See `COURSE_REQUIREMENTS.md` for verified milestones and sources.
Rejected experiments are evidence, not an automatic guarantee about grading.

MediaPipe, OpenCV, librosa and the official Apache2.0 MobileNetV2 checkpoint are
attributed in the relevant source/procedure records. Source-video metadata and
links are preserved. Some tutorial reuse licenses are unspecified; those videos
and their audit images remain local, outside redistributed deliverables.

Codex and its subagents searched sources, selected and visually reviewed intervals,
wrote code/tests and analysis, ran experiments and drafted these documents.
Implementation, tests and document text were copied directly from generated
outputs. The group must verify the work and retain this disclosure in submissions.
