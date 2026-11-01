# Bounded model failure diagnostics

This is an audit of the existing fixed model, not a model-selection or
improvement experiment. Three diagnostic families were declared in
`procedure.json` before scoring. No shared feature/classifier implementation,
source label, production model, or reserved evaluation source was changed.

## Main finding

The implementation can recognize the already-seen held appearances, but its
distance representation does not group different instructors' examples by chord
reliably. Its grayscale and edge components often favor different labels. In
particular, grayscale layout defeats useful G evidence in the edge block. A
simple pixel/class-index implementation failure is not indicated by these
checks; incorrect semantic labels or precise played voicings are not ruled out.

## Fixed-data and implementation checks

- Every scored video matches its pinned source SHA-256.
- All V5/V7 sample metadata and original control results reproduce exactly.
- V7's first 112 samples and all their original feature vectors are identical
  to V5. Only the 36 explicitly admitted Justin training frames were added.
- Every applicable development comparison keeps all 40 Will timestamps.
- All classification uses the existing Euclidean 3-NN and fixed intensity/edge
  normalization. No threshold, weight, architecture, or parameter sweep occurs.
- MB, GuiFiR, and other reserved instructor data were never opened.

## 1 Known appearance versus independent source

These checks use only the 108 V7 training frames; Will is not used for this
family. All three chord classes remain available in every fitting fold.

| Training-only check | Correct | Interpretation |
| --- | ---: | --- |
| Query training rows with self included | 108/108 | Plumbing check only |
| Exclude only the queried frame | 108/108 | Other adjacent frames of its held pose remain |
| Exclude the entire original recording | 7/108 (6.5%) | Pooled original-source out-of-fold predictions |
| Exclude the entire instructor | 31/108 (28.7%) | Pooled instructor out-of-fold predictions |

In the single-frame exclusion check, **all 324 neighbor slots** belong to the
same original held interval as their query. None is an exact duplicate feature
vector at tolerance 1e-6, but the median nearest adjacent-frame distance is only
0.203. Thus the apparently perfect result does not rely on byte-identical
copies: strongly correlated frames are already enough to make this check easy.
Three agreeing neighbors are three frames of the same hold, not three
independent demonstrations.

For **102 of 108** training queries, a wrong chord by the same instructor is
closer than a correct chord by another instructor. That occurs in all 36 Andy
and 36 Justin queries, and 30/36 Tony queries. Median distances are 1.263 to
the nearest wrong-chord same-instructor example versus 1.380 to the nearest
correct-chord other-instructor example. This directly demonstrates source-linked
clustering in this feature space. Instructor, view, guitar, lighting, and
framing are bundled, so it does not identify which one is individually causal.

Original-source folds contain unequal numbers of classes: each Andy/Justin
video contains one held chord, while Tony's single source contains all three.
We therefore report the pooled prediction of every row exactly once, not an
average of three-class F1 scores over monoclass folds. Source exclusion is
harder here partly because the other chords from the same instructor remain as
nearby distractors. All six individual Andy/Justin source folds get 0/12; the
Tony fold gets 7/36. Instructor folds get Andy 12/36, Justin 12/36, Tony 7/36.
These are descriptive diagnoses on a small known training corpus, not new
generalization estimates.

## 2 What the two feature blocks contribute

An intervention zeros one existing 256-dimensional block in both fitting and
query features. Coordinates, examples, feature scales and k remain fixed.
Intensity-only exactly reproduces the already recorded grayscale control.

| Data and retained block | Correct / 40 | Recall G | Recall C | Recall D |
| --- | ---: | ---: | ---: | ---: |
| V5 intensity plus edges | 17 | 0/13 | 3/13 | 14/14 |
| V5 intensity only | 13 | 0/13 | 13/13 | 0/14 |
| V5 edges only | 19 | 6/13 | 0/13 | 13/14 |
| V7 intensity plus edges | 10 | 0/13 | 10/13 | 0/14 |
| V7 intensity only | 13 | 0/13 | 13/13 | 0/14 |
| V7 edges only | 13 | 11/13 | 0/13 | 2/14 |

The grayscale block alone predicts C for all 40 frames in both versions. The
edge block preserves some G evidence, but fails C, and after the Justin addition
also loses most D. Neither block is a viable three-chord solution.

For each wrong combined vote, `distance_block_margins.json` compares the nearest
example of the winning wrong class with the nearest correct-class example.
Squared Euclidean distance separates exactly into intensity and edge terms;
the code verifies their sum against the complete distance difference.

For **all 13 G errors** in both V5 and V7, intensity favors the wrong C example
and edges favor a correct G example, but the combined distance still favors C.
Removing intensity changes V7 G recall from 0/13 to 11/13. This identifies a
specific causal dependence of these fixed decisions on the intensity block;
it does not establish that all G contacts are visible or the edge representation
understands fingers. Edges can represent neck/string, room, clothing, and skin
boundaries alike.

The conflicting blocks are not a uniform weight imbalance: V5's ten C errors
are the reverse pattern, with edges favoring a wrong label despite intensity
favoring C. V7 has that pattern for its three C errors and thirteen D errors;
the remaining D error is wrong under both distance terms. A single generic
claim that one block is always better is therefore unsupported. V5's 47.5%
edge-only accuracy is not promoted: C recall is zero and recording-majority
accuracy remains 1/3.

## 3 Approximate spatial occlusion is inconclusive

Before scoring, a representative image audit fixed one rectangular hand/neck
band per instructor, shared across all that instructor's chords. Deleted pixels
become uniform gray128 on the same 128-by-128 canvas; the retained region is
not resized. The complementary condition retains only the peripheral strips.

The retained-band condition predicts D for all 40 development rows (14/40).
The peripheral condition predicts G for all 40 (13/40). Both match a trivial
constant-class control; neither demonstrates semantic chord recognition.

**This is not a clean skin-versus-background experiment.** The masks retain
neck and surrounding context, differ by instructor, alter normalization, and
introduce sharp artificial Canny boundaries. Tony C's hand reaches the original
crop edge, so its whole crop is retained and its peripheral input is uniformly
blank. That correction was made after image review and before any scores, with
the initial proposal retained in ignored scratch. Therefore this family cannot
prove which anatomical/background pixels cause the model's errors, or prove
that background is their sole cause. It is recorded as an inconclusive bounded
intervention, rather than tuned to produce an apparent explanation.

Actual coarse-grid views also show that the same normalized ROI convention does
not produce anatomically matched inputs: Will includes substantial room/chair
above the neck while tutorial hands and necks occupy different fractions of the
image. That visual observation and source clustering motivate a field-of-view
audit, but they are not a separately isolated causal result.

## What this supports next

Before more model tuning, review anatomical framing and labels with a human,
sample independent held/reformed shapes instead of adding mostly adjacent
frames, and evaluate using whole-source/instructor exclusions. A later method
should preserve the evidence each chord needs without treating three almost
identical frames as independent neighbor votes. These are hypotheses for future
work; this audit implements no replacement classifier or prototype selection.

The supported diagnosis is **appearance/source mismatch and conflicting coarse
distance cues**, with correlated-frame overoptimism. It is not proven label
corruption, a particular finger/voicing error, or an assertion that every future
alignment, landmark model, or pretrained visual encoder must fail.

## Reproduce and inspect

From the repository root, choose a fresh output folder:

```sh
.venv/bin/python results/model_audit_diagnostics/run.py --output scratch/new_model_audit
```

The runner refuses existing output directories. `procedure.json` remains next
to the runner and pins both source protocols; `run1/metrics.json` references its
hash. Detailed training neighborhoods, fold assignments/predictions and
distance-block margins are in `run1/`. Pre-score photographs/mask audits remain
only in ignored `scratch/model_audit_diagnostics/`; their hash is retained in
the procedure. No original experiment result was overwritten.

`run1/run_log.txt` preserves the original execution summary.
`run1/execution_metadata.json` records protocol/video hashes, runner hash,
reference checkpoint `c1cc0df`, and a transparently marked post-run capture of
relevant function-source hashes. It is not a claim that the original run used
a clean checkout. Reproduction requires identical samples, descriptors and
numerical baseline results, not identical whole-file hashes: unrelated I/O or
metric repairs can legitimately change `online_experiment.py` or `predict.py`.
