# Continued model experiments and decisions

November 1, 2026. Adding a balanced second instructor improves the edge model,
but G recognition remains unsolved. No default model was replaced.

## Controlled results

Every row uses the same 40 development frames from three original Will
recordings and one validation guitarist. No blind final test was run.

| Experiment | Training frames | Correct frames | Macro F1 | Original recording majorities |
| --- | ---: | ---: | ---: | ---: |
| Original intensity plus edges, v2 | 36 | 12/40 (30.0%) | 0.265 | 1/3 |
| Same features plus second instructor, v5 | 72 | 17/40 (42.5%) | 0.315 | 1/3 |
| Fixed HOG plus same 3-NN, v6 | 72 | 3/40 (7.5%) | 0.050 | 0/3 |
| Same HOG plus fixed linear SVM | 72 | 14/40 (35.0%) | 0.183 | 1/3 |

The best current edge model has recall G 0/13, C 3/13, D 14/14. All five extra
correct frames compared with v2 are D. This data change helps one class; it
does not establish a useful three-chord recognizer. Recording-majority accuracy
also remains unchanged. Constant-label predictions achieve 32.5-35.0% on these
labels, so the SVM result is not a useful three-class improvement.

V5 changes only training coverage. V6 adds one fixed representation; all four
V5 control results reproduce exactly. The SVM comparison changes only the
classifier applied to the same HOG rows. No parameter search was performed.

## Added video and label review

[Tony Valley lesson 3](https://archive.org/details/Guitar_Lessons_with_Tony_Valley_-_3_More_Chords_Strumming)
adds G 65-71s, C 134-140s, and D 212-218s at 2 fps. Training now has 12 frames
per instructor per chord, balanced across Andy Stocks and Tony Valley. Tony's
three intervals belong to one original recording and stay entirely in training.
The validation intervals, labels, source groups and source hashes remain fixed.

All 36 new full frames and shared text-free crops were inspected before scoring.
On-screen chord names/diagrams support the held shapes; they lie outside the
classifier inputs. The G caption appears partway through the same continuous
held shape, and the interval stops before a camera cut. Exact played voicings,
spoken labels, and independent human verification are not claimed. See
`data/online_pilot/new_sources/tony_candidate.json` for the source, hashes,
coordinates, and evidence. A separate second-AI review of the old examples found
view/visibility differences but no certain label error; it did not verify all
old frames or exact fingerings.

Tony's source metadata has no explicit reuse license. The video and audit
images remain local and ignored by Git; do not redistribute them or imply an
open license. Final packaging should use original links/timestamps instead.
The new file matches its archive MD5 and pinned SHA-256, and its complete
audio/video decode completed without diagnostics.

## Rejected representations and module check

The fixed HOG descriptor uses 64x64 grayscale input, 16x16 blocks, 8x8 stride
and cells, 9 unsigned orientation bins, and OpenCV's default L2-Hys norm. It
produces 1764 values and uses the same tight crop. The SVM follow-up uses a
linear kernel, C=1, and fixed stopping settings on those same features. It fits
training rows only. Both changes are rejected as improvements over v5.
The motivation for this comparison is local gradient shape and contrast
normalization from [Dalal and Triggs](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf),
implemented with [OpenCV](https://docs.opencv.org/4.12.0/d5/d33/structcv_1_1HOGDescriptor.html).
That paper concerns human detection, not guitar recognition; effectiveness here
was a hypothesis to test.

The existing hash-verified MediaPipe module was also checked on the same frames
and their existing broad crops, without downloads or threshold tuning:

| Split | G usable landmarks | C usable landmarks | D usable landmarks |
| --- | ---: | ---: | ---: |
| Training | 17/24 | 0/24 | 20/24 |
| Validation | 0/13 | 2/13 | 12/14 |

With no usable C training examples, classification was skipped as predeclared.
There is no landmark accuracy/F1 to report. Only 14/40 validation frames yield
landmarks; scoring only those would hide missing evidence. This rejects the
tested cropped/default setup, not every pose model or preprocessing method.

## Invalid attempt kept separate

The Phil Shapiro C candidate failed a deeper interval audit after a run had
started: it includes a shape change and contradictory audio corroboration.
Protocol v4 and its results are marked invalid. Their numeric results are
excluded from all comparisons and model selection. The runner now refuses an
explicitly invalid protocol. Tony's selection used source labels and visual
review, not those model scores. This is a data-quality failure record, not an
accuracy result or an automatically countable development iteration.

## Decisions and next work

Keep v5 as the best recorded appearance baseline, with its G failure visible.
Do not adopt alignment, the tested HOG variants, or the current landmark setup.
Before another model choice, have a teammate verify G/C labels, visible finger
contacts, and supported fingering variants. A focused next diagnostic can test
whether missing palm/wrist context or occlusion explains the hand detector's
failures, using a predeclared full-frame versus cropped coverage comparison.

Add a complete independent instructor/source set with visible finger contacts
and reserve it from model selection. If simple descriptors still fail after
that data review, test one pretrained visual representation with the same
classifier before considering fine-tuning. Audio-assisted disambiguation is a
separate possible product decision, not an experiment already completed.

The [verified course requirements and product plan](../../COURSE_REQUIREMENTS.md)
describe the final application, deadlines and reports. The present benchmark is
small, repeatedly inspected development evidence. These tables do not establish
statistical significance, robust generalization, or a finished final product.

## Reproduction and checks

```sh
python online_experiment.py --protocol data/online_pilot/protocol_v5.json --output scratch/data_recheck
python online_experiment.py --protocol data/online_pilot/protocol_v6.json --output scratch/hog_recheck
python results/linear_hog_diagnostic/run.py --output scratch/linear_recheck
python results/landmark_video_diagnostic/run.py --output scratch/pose_recheck
python -m unittest discover -s tests -v
```

Choose new output directories. The landmark diagnostic needs the existing
asset; `scripts/download_model.py` supplies its pinned download on a fresh
checkout. All 37 unit/integration tests passed; `test_run.txt` retains the log.
New tests cover HOG behavior, unchanged original descriptors, and refusal of
invalid protocols before extraction/output. The SVM diagnostic passed synthetic
three-class and validation-truth-invariance self-checks. Full predictions,
manifests, procedures and runnable diagnostics are retained in the result
directories. No course messages, signup, submission, push, or default-model
replacement occurred.
