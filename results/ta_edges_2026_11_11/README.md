# TA edge/line experiment and nine-chord follow-up — November 11, 2026

**Canny and PiDiNet line features did not outperform the retained eight-chord
demo.** A narrow F-only route successfully adds F without reducing any existing
chord's correct count on any saved comparison. The hosted demo now uses this
nine-chord profile: **G C D A E Em Am Dm F**, plus unknown. This is a prototype
promotion on exposed development evidence, not proof of reliable new-player accuracy.

## What was actually run

The TA's algorithmic option was implemented as Canny -> probabilistic Hough ->
collinear-neighbor merging -> image-relative length filtering -> weighted 10%
pruning. The alternative replaces Canny with official pretrained PiDiNet table5,
then uses the identical line fitting. Weighting combines length, edge support and
center proximity. Hough is the offered alternative to iterative RANSAC; we did
not claim to run both. Exact constants and selection rules are in [PROTOCOL.md](PROTOCOL.md).
[PROTOCOL_INITIAL.md](PROTOCOL_INITIAL.md) preserves the extraction audit's
original protocol hash; the later bounded extensions are explicitly recorded.

PiDiNet revision `d21aa881ed9c628571636fad39acfe1fad517ebd` and checkpoint/source
hashes are in [upstream.json](upstream.json). The official equivalent-convolution
conversion was numerically checked before GPU use. Source and checkpoint remain
local with the research-use license; no upstream code was copied into the app.

Frozen ImageNet MobileNetV2 encoded RGB and both fitted-line rasters. The same
training data, balancing, source validation and .4 cutoff were used for all five
branches. The initial kernel classifiers were weak even for RGB; their full
results remain in `eight/`. One declared softmax comparison on the cached features
provided a stronger matched check. Epoch 20/40/80 selection used only Justin's
training-source examples, never these benchmarks. Ties select plain RGB; the
RGB+Canny result below is a diagnostic, not a model selected on external scores.

| Softmax head / retained control | Good Guitarist, holds | Marty, windows | Released performer, holds | Original tutorial, holds | Will, frames | HF, photos |
|---|---:|---:|---:|---:|---:|---:|
| Retained model 7 | **9/16** | **14/16** | **61/80** | **24/30** | 2/40 | **22/43** |
| Matched RGB | 5/16 | 6/16 | 38/80 | 18/30 | 3/40 | 9/43 |
| Canny fitted lines | 5/16 | 1/16 | 28/80 | 10/30 | 5/40 | 11/43 |
| PiDiNet fitted lines | 2/16 | 2/16 | 21/80 | 10/30 | 5/40 | 8/43 |
| RGB + Canny lines | 8/16 | 4/16 | 36/80 | 17/30 | **10/40** | 15/43 |
| RGB + PiDiNet lines | 5/16 | 3/16 | 37/80 | 14/30 | 1/40 | 10/43 |

Line features help particular reused samples but fail broad transfer. Local
overlays show many retained lines along the guitar/neck and crop boundaries;
finger contours are often broken or curved. This is a plausible limitation,
not a controlled causal finding or a rejection of every possible edge pipeline.
The local gallery is ignored because raw source images are not redistributed.

## Nine chords: add F while preserving the existing head

The user's corrected target is nine, not ten: add **F only**. Restore 79 training
video frames and 48 reserved-performer frames explicitly labelled F in their
original annotations, plus four audited Owen F-as-other training fields. Add
28 existing F training photographs; seven validation and two test photographs
retain the original scene splits. Pixel hashes reject exact train/evaluation
overlap. No Will/Marty/Good Guitarist frames enter training.

| Nine-chord comparison, same nine-chord truth | Good Guitarist | Marty | Released performer | Tutorial | Will | HF | F photos |
|---|---:|---:|---:|---:|---:|---:|---:|
| Retained eight-chord model, cannot output F | 9/16 | 14/16 | 57/80 | 24/30 | 2/40 | 22/43 | 0/2 |
| Replace head with nine-chord kernel | 6/16 | 8/16 | 68/80 | 23/30 | 0/40 | 22/43 | 1/2 |
| Bounded ImageNet full-network fine-tune | 6/16 | 9/16 | 49/80 | 23/30 | **27/40** | 6/43 | **2/2** |
| **Retained head + F-only route** | **9/16** | **14/16** | **68/80** | **24/30** | 2/40 | **22/43** | 1/2 |

The eight-chord table's 61/80 and nine-chord baseline's 57/80 use different
truth vocabularies: F was previously unknown. **57 -> 68 is the matched gain**;
do not present 61 -> 68 as that same comparison.

The full-network recipe selected epoch 5 from six validation epochs, then refit
five epochs on all training data (222 seconds on the local GPU). Its better Will
score did not compensate for source regressions; it is not deployed.

The retained route shares model 7's existing image features with the selected
nine-class kernel. It consults that head only for F; otherwise all eight-class
logits are preserved. Threshold **.5** was selected using Justin training-source
examples and seven F validation photos, preserving every previously correct
Justin frame. It recovered 3/7 validation F photos. Selection and every candidate
threshold were frozen before scoring the route; see `nine_f_route/freeze.json`.

The route correctly identifies **11/12 reserved F holds** (36 individual frames
trigger the route) and **1/2 reserved F photographs**. No override occurs on any
Good Guitarist, Marty, original tutorial, Will or HF input. All existing chord
correct counts, including the released performer, are preserved. The source-level
balanced-accuracy and F-support promotion gates pass. F output is a categorical
route, **not calibrated 100% confidence**.

## Verification and reproduction

Run these commands from the current checkout after `npm ci`.

```sh
python3 results/ta_edges_2026_11_11/recheck.py
npm test
npm run build
```

`recheck.py` independently recounts 3,835 saved decisions, checks confusion
matrices, thresholds, baseline reproduction, the selected detector hash and
promotion gates without Torch or raw media. `verification.json` records it.
The browser export compares NumPy routing, native Torch and ONNX decisions on
all 3,157 cached fields; its receipt is `browser_export.json`. Batched native
inference timings exclude browser scheduling and decoding.

The [production receipt](deployment.json) identifies the published source commit,
Vercel deployment and model hash. The live site visibly lists all nine chords,
recognizes the selected two-second F I/O fixture, displays `133211`, and downloads
the F chord sheet with no console errors. Local playback, seeking and F -> G -> F
manual correction also pass; see [workflow receipt](browser_workflow.json).
This successful fixture was selected for workflow verification and adds no
independent accuracy evidence. Screenshots and test videos remain local.

The original model self-check, training and ONNX export scripts are in the archived revision.
Create an isolated checkout, then install the dependencies listed in that checkout.

```sh
git worktree add --detach ../fret-experiment-history 3a5bea50b4ae806ae2409df993981cf4aafadc06
cd ../fret-experiment-history
python ta_edge_experiment.py selfcheck
```

To repeat fitting there, reconstruct the local teaching, Marty and TA input
caches using the original preparation scripts and audits. Download the pinned
PiDiNet repository to `scratch/ta_edges_20261111/pidinet-master`, including its
`models/`, `LICENSE` and `trained_models/table5_pidinet.pth`. Then run, in order:

```sh
python ta_edge_experiment.py extract
python ta_edge_experiment.py eight
python ta_edge_experiment.py nine
python ta_edge_softmax.py
python nine_chord_followup.py train
python ta_edge_experiment.py gate
python scripts/export_nine_browser_model.py
```

Use a new output location or checkout: first-run guards intentionally reject
overwriting evidence. GPU access accelerates extraction and the fine-tune;
CPU is supported. Training ran on local compute. The selected F detector and
decision ledgers are in the current checkout. The archived revision contains the
softmax heads, full-network diagnostic checkpoint, training configuration and
reproduction code. Rejected large kernel weights remain local.

Only one released performer and two reserved F photos test F transfer. Public
person overlap and provisional teaching labels remain unresolved. The two Marty
windows per chord often show the same held shape. These counts must not be
pooled or described as independent performances. For further broad improvement,
the measured need is source-diverse guitar-specific examples of C/Em/Am and F,
with verified labels and untouched performer-level evaluation; another blind
architecture search is not justified by this run.
