# TA check-in: Guitar Chord Tab Creator

Group 26: Amiel Shah, Sachith Mankala, Will Sanz. Evidence reviewed November 7, 2026.

**Follow-up completed:** [V7](results/online_pilot_v7/README.md) adds the audited
JustinGuitar instructor with fixed settings and the same benchmark. It regresses
from 17/40 to 10/40 (42.5% to 25.0%, macro F1 .315 to .148). C rises 3/13 to 10/13,
D falls 14/14 to 0/14, and G stays 0/13. Keep V5 as the better checkpoint. This
fulfills the instructor-addition experiment. The current Markdown supersedes the
historical PDF and bundle snapshots before V7. The [model audit](MODEL_AUDIT.md)
records the subsequent failure diagnostics, software repairs and 50 passing tests.

## What we are bringing

**Assignment-checkpoint follow-up:** the fixed 24-frame
[U-Net versus MediaPipe comparison](results/pose_checkpoint_diagnostic/README.md)
is complete. The frozen class checkpoint produces outputs on 24/24 frames but
only 4/62 provisional visible-tip references meet the 10% tolerance, versus
MediaPipe 448 at 21/62 (12/24 outputs). Among 12 frames with enough visible
references, adequate poses are 0/12 versus 3/12. Reject this frozen checkpoint.
References are independently AI-reviewed, not human ground truth. The assignment
is unchanged, and no downstream chord score or fine-tuning result is claimed.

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
6. Adding the third instructor, Justin, regressed to 10/40: C improved, D collapsed,
   and G stayed at zero. The audit gets 108/108 when adjacent frames of the same
   hold remain, but only 7/108 after source exclusion and 31/108 after instructor
   exclusion. Coarse appearance and correlated examples are the limiting evidence;
   the spatial-mask test did not isolate background as the cause.
7. We now prioritize human visibility/label review, independently reformed holds,
   and one justified hand/fretboard-relative feasibility test before more tuning.
   The pipeline demo includes mistakes; it is ready for a candid progress review.

## Fixed benchmark and label provenance

V5 contains 72 training frames: two instructors, 24 frames per chord, drawn from
four original tutorial files. V7 adds 36 Justin frames, totaling 108 training
frames from three instructors (36 per chord). The 40 development frames come from nine strum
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

The model comparisons below retain the same 40 development timestamps. Training
is 36 frames for V2/V3, 72 for V5/V6 and their diagnostic variants, and 108 for V7.
No smoothing is used in these comparisons.

| Experiment | Correct | Macro F1 | Decision |
| --- | ---: | ---: | --- |
| V2 grayscale + edges, Andy only |12/40|.265| Source-separated reference |
| V3 same features, manual fretboard warp |1/40|.026| Reject this fixed geometry/FOV/resampling setup |
| V5 same model, balanced second instructor |17/40|.315| Keep as current visual reference; G still fails |
| V6 HOG +3-NN |3/40|.050| Reject |
| Fixed HOG + linear SVM |14/40|.183| Reject; only D recognized, matches constant-D accuracy |
| Full-frame / padded hand detection +3-NN |0/40 each|.000| Reject;37/40 and40/40 missing detections respectively |
| Frozen MobileNetV2 +3-NN / linear SVM |12/40 /6/40|.154 /.108| Reject; background3-NN is higher at21/40 |
| V7 same model, balanced third instructor |10/40|.148| Reject revision; seven C errors fixed, 14 new D errors, G still zero |

The separate [causal diagnostics](results/model_audit_diagnostics/README.md) use
the 108 training frames for these pooled exclusion checks:

| Training-only check | Correct | Meaning |
| --- | ---: | --- |
| Exclude only the queried frame |108/108| All three neighbors remain from the same held interval |
| Exclude the original recording |7/108| Poor source transfer; all fitting folds still cover G/C/D |
| Exclude the instructor |31/108| Poor transfer across the three known instructors |

For 102/108 queries, a wrong chord from the same instructor is closer than a
correct chord from another instructor. Intensity and edges also conflict: removing
intensity restores some G predictions but loses C. These explain dependence on
source appearance and feature blocks; they do not identify a particular physical
cue or establish a replacement model. Spatial masks were inconclusive. See
[MODEL_AUDIT.md](MODEL_AUDIT.md) for the bounded conclusions and independent review.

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

November 7 checks fully decoded the 6.52-second H.264/AAC montage and ran the V5
model on the known D third-strum clip: all 74 frames produced D. These verify
known-input runtime behavior and add no independent recognition-accuracy evidence.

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
All 50 automated tests pass; the model export also asserts exact V5 results and
training-only rows. Full recognition quality on unseen people is not established.

## Concrete work after this check-in

1. **Confirm visibility and labels with a guitarist.** Review representative G/C/D
   frames, mark visible finger/string/fret relationships, and flag occluded or
   ambiguous contacts. Confirm the group's responsibilities and the narrowed
   reference-fingering product scope with the TA.
2. **Acquire independent holds under matched conditions.** Prefer a continuous
   C/G/D lesson or progression with repeated releases and reformed shapes under
   one camera/guitar/lighting setup. Balance holds by chord and instructor; group
   by original source before splitting. Keep MB unscored and reserved. The Tom
   Godfrey lesson is a lead, not already verified/admitted training data.
3. **Test geometry feasibility before another model change.** Use the visibility
   annotations to justify one hand/fretboard-relative representation. Freeze its
   procedure and compare on fixed data with all-class recall, constant/background
   controls and whole-source/instructor exclusions. Do not tune another weight
   grid on the same 40 development frames.
4. **Then evaluate a continuous product flow.** On an agreed recording condition,
   measure unknown coverage, chord duration accuracy and transition timing. Keep
   the iteration ledger, failure cases, member duties and AI disclosure explicit
   for the November 20 midterm. Afterward, complete at least three further
   evidence-based iterations for the December 6 demo and December 10 final package.

[GuiFiR](https://github.com/kmu-ee-ailab/guifir_dataset) remains a geometry-data
lead, not admitted chord training/evaluation data. Its locally downloaded archive
has hand/neck boxes, but source/time mapping CSVs contain placeholders and source/
instructor independence is unresolved. Labels may be pseudo ground truth;
24,056/29,051 training rows describe a single played string, `20` means not played,
and string order is undocumented. Literal G/C/D arrays were absent in either
order, so these are not ready-made held-chord labels. Resolve semantics and source
groups before use; keep its validation/test assets unused. See
`data/online_pilot/new_sources/guifir_access.json`. Preserve research/education
terms and do not mirror the archive.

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
