# Hugging Face C/G/D training experiment — November 8, 2026

Frozen before actual fitting/scoring. User requested training on
https://huggingface.co/datasets/dduka/guitar-chords . Current revision is the same
4781653699f22293e7ee6109871565595737b1a5 used for the original small image pilot.
This is a new neural experiment on the larger C/G/D subset, not a new dataset
source or finger-to-fret supervision. The published repository supplies image
class folders; no boxes, finger/string/fret relationships or person/video IDs.

## Fixed data

All 533 C/G/D files downloaded/reused at the pinned revision; prior raw files and
original data/image_manifest.json are unchanged. Supplied split counts before
cleaning:400 train,90 valid,43 test. Detect contradictory identical-source/input
labels and fail; retain one representative per named source, decoded pixel hash
or model-visible hash, prioritizing test then valid then train.

Pre-score visual review of all 335 deduplicated image thumbnails found 12 named
sources with instructional text/chord diagrams. Exclude all variants of these
sources, identified in exclude_sources.json, before fitting. Do not select exclusions
from model errors. Remaining:193 train (C130/G31/D32),87 valid (29/class),43 test
(C14/G14/D15). Exact counts/hashes/exclusions in data_audit.json and manifest.json.

One hundred closely spaced C frames named frame_2024-07-17... share a conservative
capture group for training loss weights. Their combined weight equals one named
source within C; each class receives equal total loss weight. This is not a claim
that other filenames are independent players/holds. Person/video grouping and
non-exact near-duplicate independence remain unresolved. Many photos are visibly
rotated/color augmented and share scenes across splits; supplied split scores
will be exploratory, not evidence of unseen-player performance. The original
project already inspected this dataset's official test split during development.

## Model and bounded selection

Reuse supervised_model.py preprocessing and checkpoint format, existing predict.py
.pt runtime, and supervised_train.py pretrained/cache/train_stage helpers. Whole
supplied RGB image is aspect-fit/padded224; no invented hand boxes. Initialize
MobileNetV2 ImageNet1K_V1 from the existing official weights SHA256
b03531047ffacf1e2488318dcd2aba1126cde36e3bfe1aa5cb07700aeeee9889 . Three labels C,G,D.
Seed581, deterministic CPU/four threads, batch16, fixed pretrained BatchNorm.
Frozen-head AdamW lr .001,weight_decay .0001; choose10/20/30 epochs on valid image
macro F1, earlier ties. Then features[14:]+head fine-tuning lr .0001/.001 for5/10/15
epochs, same validation rule. No extra architecture, seed or augmentation search.
Test/external pixels do not enter fit forward passes or checkpoint selection.
Both frozen and fine-tuned candidates are retained, without external-best selection.

## Evaluation after selection

Score frozen/fine-tuned, matched-data appearance3NN(edge weight1), constant C/G/D on
identical prepared inputs. Report image confusion/accuracy/F1/per-class recall.
Then score both candidates and controls on the already-exposed Jo/Megan60 frames
(30 holds, per-instructor aggregation) and old Will40 frames, using the frozen
corrected hand fields from the prior pilot. Input field differs from full supplied
HF images; disclose this domain/field-of-view shift. HF person overlap with these
public instructors cannot be fully ruled out, so no fresh independent claim.
Do not use MB or GuiFiR reserved evaluation material.

Run an actual opt-in .pt video export on a permitted Will clip and decode it fully.
Do not replace V5, the legacy default or earlier evidence on this experiment's
scores. No automatic promotion; this training task is exploratory. Human label/
voicing verification remains outstanding. No raw dataset images are redistributed.

## Scope and verification

New hf_chords_experiment.py and tests/test_hf_chords.py, one extra CPU CI test step,
and this results folder. Existing training recipes/defaults and assignment files
are untouched. Existing environment/interpreter used with -B, no package changes.
Four targeted tests pass, including test-forward isolation, safe loadable output,
deduplication priority, conflicts, capture grouping and changed-input rejection.
Save exact code/data/weight/checkpoint hashes and reproduction commands. Assignment
inventory/hash baseline is taken for this task and compared after training.
