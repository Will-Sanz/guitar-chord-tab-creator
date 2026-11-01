# Online tutorial pilot

Collected November 1, 2026. This is a deliberately small C/D/G development
experiment that preserves the proposal's video-to-chord goal. It does not add
exact tablature, solos, automatic localization, or audio inputs.

## Downloaded video sources

The initial collection contains nine complete videos (124,038,184 bytes).
Tony Valley lesson3 was added for v5/v6, making ten sources in those catalogues.
Videos are stored locally in `videos/`, which is excluded from Git.
Protocol files pin download URLs, SHA-256 hashes,
archive MD5 values, attribution, stated license, and intended use. Original
Internet Archive metadata is retained beside this file. No media was uploaded
or published by this experiment.

| Source | Files | Use | Terms listed by source |
| --- | ---: | --- | --- |
| [Andy Stocks Guitar School C, D, G lessons](https://archive.org/details/Theguitarschool-BeginnersGuitarLessonPart5CMajorChord102) | 3 | Training; color shot at 35-41 seconds in every lesson | Archive lists public-domain dedication; uploader identifies the school |
| [iPlayMusic beginner series](https://archive.org/details/iPlayMusicIncBeginnerGuitarLessonSeriesFromiPlayMusic_2) | 3 | G lesson, D lesson, and chord transitions; reserved, not scored | CC BY-NC-SA 2.5; produced by Quincy Carroll and Stewart Putney |
| [Phil Shapiro Guitar Minor Chords](https://archive.org/details/guitarminorchords) | 1 | Candidate for later Am/Em annotation; not scored | Archive lists public-domain dedication |
| [Phil Shapiro Guitar Major Chords](https://archive.org/details/guitarmajorchords) | 1 | Inspected only; no reliable interval labels prepared | No explicit license in archive metadata; excluded from training and scored evaluation |
| [Aaron Wolf Rhythm Guitar Lesson](https://archive.org/details/RhythmGuitarLesson) | 1 | Candidate for later rhythm work; not scored | Metadata lists CC BY-SA 3.0; end card says 4.0; discrepancy retained |
| [Tony Valley lesson3](https://archive.org/details/Guitar_Lessons_with_Tony_Valley_-_3_More_Chords_Strumming) | 1 | Balanced C/D/G training in v5/v6; source captions excluded from inputs | No explicit metadata license; local-only analysis, no redistribution/open-license claim |

These are source-listed terms, not independent verification of ownership.
Full downloads passed the archived MD5 checks. All nine complete audio/video
decode attempts finished with exit code zero, but the C tutorial reports H.264
frame-number anomalies; see the retained diagnostics in `media_validation.json`.
Selected training frames decoded and were visually reviewed. Minor-chord and rhythm videos do not yet have verified
frame labels. A video about a chord is not automatically labeled throughout:
introductions, gestures, camera cuts, and transitions must be excluded.

## Frozen development benchmark

- Training: three Andy Stocks lessons, 12 frames each, sampled at 2 fps from
  35 inclusive to 41 exclusive seconds. Titles, diagrams, and logos are excluded
  from every classifier crop. Labels use the lesson title, visible diagram,
  and a visual check of the held shape. They still need a second human review.
- Validation: 40 sampled frames from nine existing Will strum clips, representing
  three original recordings and one guitarist. All segments of an original remain
  in validation. None enter this experiment's training set. Labels originate from
  the user-supplied chord filenames, not an audio classifier.
- No train/validation instructor overlap. The runner rejects shared instructors,
  source groups, video paths, byte-identical source files, and exact decoded frames
  across splits. It does not automatically detect all recuts or near duplicates.
- The validation recordings were inspected in previous project development.
  This is a development benchmark, not a new blind test. The reserved iPlayMusic
  footage has been visually inspected but has not been scored; it is not a
  pristine blind test either. It covers G/D only, not a complete C/D/G benchmark.
- Every variant uses the same frames and k=3. No smoothing, label input, or audio
  input is used. Crop coordinates are shared across all chords for each creator.
- Report source-majority accuracy over three original recordings, alongside
  frame accuracy and macro F1. The nine segments and 40 correlated frames do not
  constitute nine or 40 independent recordings.

## Measured iterations

`protocol.json` was fixed before the first scoring run. `protocol_v2.json` records
the subsequent crop correction; the original protocol and results remain intact.

| Variant | V1 correct / 40 | V1 macro F1 | V2 correct / 40 | V2 macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Broad grayscale baseline | 13 | 0.217 | 13 | 0.217 |
| Tight grayscale | 10 | 0.139 | 10 | 0.171 |
| Tight grayscale plus fixed Canny weight 1 | 9 | 0.130 | 12 | 0.265 |
| Background control | 13 | 0.164 | 13 | 0.164 |

Every variant gets only one of three original recording majorities correct.
A constant G prediction also gets 13/40 frames correct, matching broad grayscale
accuracy. This task remains unsolved. V2 improves the edge variant, but it does
not establish reliable recognition or superiority on new players.

The Ed-aligned reasoning is: expose a failure on separate-source footage; test
tighter framing without changing the classifier; inspect the crop failure;
correct the shared crop; remeasure the same frames; retain the negative results.
Reject tighter grayscale as an improvement. Keep corrected framing for future
experiments; treat edges as an unresolved accuracy/F1 tradeoff, not a deployment
win. Dataset acquisition alone is not counted as a model-performance iteration.

The [fretboard alignment follow-up](../../results/online_pilot_v3/README.md) now
tests manually marked geometry on this exact benchmark. It reduces grayscale
accuracy from 25% to 5%, and the edge variant from 30% to 2.5%; all original
controls reproduce exactly. This alignment is rejected. The linked review
records the method, limits, and next steps: independent label review, more
instructors, one representation comparison, then continuous progressions.

## Reproduction

The [continued data and feature comparisons](../../results/online_pilot_v6/README.md)
add Tony Valley as a second training instructor. Edge accuracy improves from 30%
to 42.5%, but G recall remains zero. The HOG/3-NN and HOG/linear-SVM follow-ups
are unsuccessful; the existing landmark module also fails the coverage check.
V4 is explicitly invalid after its Phil C interval failed label review and is
excluded from all reported comparisons. See the [course requirements](../../COURSE_REQUIREMENTS.md)
for the verified final deliverables and report schedule.

From the repository root, using the existing environment:

```sh
python online_experiment.py --download --output scratch/online_v1
python online_experiment.py --protocol data/online_pilot/protocol_v2.json --output scratch/online_v2
python online_experiment.py --protocol data/online_pilot/protocol_v3.json --output scratch/online_v3
python online_experiment.py --protocol data/online_pilot/protocol_v5.json --output scratch/online_v5
python online_experiment.py --protocol data/online_pilot/protocol_v6.json --output scratch/online_v6
python -m unittest discover -s tests -v
```

The first command downloads the catalogued tutorials and verifies their hashes.
Existing recorded clips are already in this repository. Each output directory
must be new. Saved evidence is in `results/online_pilot_v1/` and
`results/online_pilot_v2/`; the class-facing report is `report/online_pilot_review.pdf`.
The original five-chord model and proposal have not been replaced.

## Other research sources inspected

- [GuiFiR](https://github.com/kmu-ee-ailab/guifir_dataset): real video clips and
  tablature/pose annotations; promising for the longer-term fingering angle.
  Requires its archive and careful interpretation of ground truth versus pseudo
  labels. Its dataset terms permit noncommercial research but prohibit mirroring
  assets. Not acquired or evaluated here.
- [GAPS](https://aim-qmul.github.io/GAPS/): classical-guitar performance videos,
  audio and aligned scores; a possible later transcription direction, with more
  annotation work to recover the five open-chord classification task. Not acquired.
- [Guitar-TECHS](https://zenodo.org/records/14963133): explicitly releases audio
  only, despite recording some signals with video devices. Not suitable as visual
  chord training data.
- [dduka/guitar-chords](https://huggingface.co/datasets/dduka/guitar-chords): the
  existing still-image source; not a substitute for a video benchmark.

Codex searched sources, prepared the protocols, wrote the runner and new tests,
executed the experiments, and drafted this analysis. Group members must review
labels, understand the method, retain the AI-use disclosure, and confirm course
expectations with the TA. No TA signup, message, or course submission was made.
