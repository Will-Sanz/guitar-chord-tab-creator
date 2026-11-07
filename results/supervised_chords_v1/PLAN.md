# Supervised C/G/D pilot preregistration — 2026-11-07

Status: proposed for independent review; no training or external scoring yet.

## Question and scope
Does direct chord supervision improve whole-instructor transfer over matched-data
appearance and frozen features? Keep legacy five-class default and selected V5
unchanged unless the gates below pass. This is a pilot, not proof that 60 holds
are sufficient. The failed frozen assignment pose checkpoint is excluded.

Touch points: new supervised data/training runner and manifest; optional model
adapter in predict.py; existing crop_roi, appearance_features, knn, metrics,
VoteFilter and reference_tab are reused. Tests cover preprocessing, labels,
groups, loading and exports; existing callers/tests and model identities remain
compatible. Documentation/TA deck and CI are updated after concrete results.
Raw public footage, crops and unresolved-license metadata stay ignored locally.

## Data before model fitting
Target four train instructors × C/G/D × five independently reformed holds = 60,
and two new external-development instructors × C/G/D × five = 30. Two sampled
frames per hold (one-third and two-thirds of stable interval) are the maximum.
A repeated strum without releasing/reforming is NOT another hold. Require release/
reform interval evidence and explicit teaching-label evidence. Instructor identity,
original recording and camera setup IDs are explicit. Reposts share original ID.
All recordings from one instructor remain in one split. Require all three classes
and ≥5 holds/class in EACH scored external instructor. If only one is obtainable,
review and document that reduction before training. Any training-target adjustment
also requires pre-training reviewer assessment; no substitution with extra frames.

One normalized hand/neck ROI and one disjoint context ROI per camera setup across
all classes; no labels, diagrams or captions in either model input. Context must
exclude fretting-hand/neck and chord text, and be reviewed before scores. Pin URL,
source SHA256, hold ID, timestamps, crops, evidence, tuning/capo/variant assumptions,
uncertainty and exact decoded/model-visible input hashes. AI reviews are provisional;
no human or acoustic verification claimed. MB and GuiFiR official validation/test
stay untouched. Old Will 40 frames are secondary exposed development evidence only.

Before fitting, reviewer inspects raw interval/release evidence and exact hand/
context inputs. Freeze identities, labels, crops, exclusions and hashes in Git.

## Model recipe and bounded compute
Labels in tensor order: C,G,D. RGB crop resized aspect-preservingly to fit 224×224,
center padded with RGB ImageNet mean (rounded 124,116,104), bilinear interpolation,
then /255 and mean [.485,.456,.406], std [.229,.224,.225]. No center crop or flip.
Appearance baseline reuses original descriptor/edge_weight=1/k=3 on same crops.
Torchvision MobileNetV2 ImageNet1K_V1 weights from official PyTorch URL, byte hash
recorded before use. These are not assumed identical to earlier ONNX weights.
All NEW neural comparisons use the identical weights, preprocessing and three-logit
linear head (Dropout removed). Seed 581 for primary; confirmation seed 582 only if
primary meets promotion gates. CPU deterministic algorithms; 4 threads, batch 16.
Cross entropy; exact loss weights equalize instructor, chord, hold and frames.

Mandatory leave-one-training-instructor-out validation. At each fold fit only
remaining instructors and never inspect external scores. Frozen backbone uses
AdamW head lr=.001, weight_decay=.0001; 30 epochs, evaluate checkpoints 10/20/30.
Fine-tuning starts from selected frozen epoch, unfreezes features[14:] plus head,
AdamW backbone lr=.0001/head lr=.001, weight_decay=.0001; 15 more epochs, evaluate
5/10/15. BatchNorm stays eval (pretrained running stats fixed) throughout. Choose
one epoch budget per stage by pooled equal-hold validation macro F1, ties to earlier
epoch. Fine-tune fold head initialization must use frozen budget selected across
folds, not fold-specific external information. Refit all training instructors for
chosen budgets before first external scoring. Reuse cached frozen prefix/features
when exactly equivalent. Log every checkpoint-selection score and run configuration.

Apply the same frozen/fine-tuned capacity and internal selection to context crops.
Also include appearance context and all three constant predictors. No augmentation
in initial ladder. Maximum initial neural runs: four folds + refit for each of hand/
context; two stages. Do not sweep other architectures or hyperparameters.

## Evaluation and exact promotion rule
Frames: hard argmax, no smoothing/rejection. Holds: mean frame probabilities then
argmax for neural models; majority frame labels for 3-NN; tie to first label in
C,G,D order. Every eligible frozen hold remains in coverage/error denominators;
decode/preprocessing failure aborts with explicit error, never silently drops rows.
Report frame metrics separately. Primary metrics equal-weight holds: macro F1,
per-class recall, confusion, accuracy, unknown coverage, counts by instructor/source.
Report aggregate and EACH external instructor. With exactly five holds/class a
recall ≥.50 requires at least 3/5; sample limits are explicit, no significance claim.

Promote fine-tuned hand candidate only if macro F1 ≥.60 and each class recall ≥.50
both aggregate and for EACH new development instructor; aggregate macro F1 exceeds
EVERY matched appearance, frozen-hand, context (appearance/frozen/fine-tuned) and
constant control by ≥.05 and per-instructor macro F1 strictly exceeds each control.
Confirmation seed 582 with SAME selected budgets must independently meet all gates,
otherwise no promotion. Confirmation reruns frozen-hand and both neural context
controls at seed 582, using each arm's seed-581 internally selected budgets; the
candidate must beat these contemporaneous controls (appearance/constants unchanged).
No external-best seed/checkpoint selection. A stronger
context result blocks recognition claims; controls do not isolate physical cause.
Independent reviewer recomputes from prediction/label tables, audits splits,
selection, leakage and representative successes/failures before decision.

## Bounded corrections and completion
After initial external score it is explicitly EXPOSED development, never blind test.
MB remains untouched final reserve. If initial gate fails, diagnose with reviewer and
perform one justified single-factor correction, at most two, frozen before fitting.
Prefer mild training-only brightness augmentation OR one visibility/crop intervention
OR new genuinely independent holds, chosen from error evidence. Repeat grouped
selection and matched controls for changed factor; retain original and all failures.
Do not lower gates. Later gains on exposed development are provisional and require
untouched evaluation before promotion or broad claims. Corrective runs on exposed
development cannot replace V5/default; keep them explicitly provisional and runnable.
Do not consume MB during this task.

Whether promoted or rejected, finish tested runnable inference, full video exports,
reviewed records and reproduction commands, CI/commits/push, TA documents/native deck
with rendered slides. Assignment inventory and critical hashes must match before/
after; no cells or package changes. Failed scientific objective remains unmet.
