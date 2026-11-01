# Fretboard alignment experiment and next steps

November 1, 2026. **Decision: reject this alignment method as an improvement.**
No classifier, detector, smoothing, or extra chord class was added.

## Controlled comparison

Training remains the same 36 tutorial frames. Validation remains the same 40
frames from three original Will recordings, split into nine strum segments.
The source hashes, sampling intervals, labels, k=3, and edge weights 0/1 are
unchanged. All four V2 control results reproduce exactly; see `comparison.json`.
The source-group majorities, rather than the nine segments, count recordings.

| Representation | Before alignment | After alignment | Macro F1 before | Macro F1 after | Recording majorities before and after |
| --- | ---: | ---: | ---: | ---: | --- |
| Tight grayscale | 10/40 (25.0%) | 2/40 (5.0%) | 0.171 | 0.038 | 1/3 to 0/3 |
| Tight grayscale plus Canny | 12/40 (30.0%) | 1/40 (2.5%) | 0.265 | 0.026 | 1/3 to 0/3 |

The broad grayscale control remains 13/40 (32.5%), macro F1 0.217, and 1/3
recording majorities. A constant G prediction also gets 13/40. No tested
representation establishes a useful cross-instructor recognizer.

For grayscale, alignment fixes two errors but breaks ten previously correct
frames. With edges it fixes one error but breaks twelve. These frame counts
are correlated development observations, not independent trials.

## What alignment means here

Four manually estimated corners mark the nut-to-third-fret region. A perspective
transform maps those corners to the same rectangle in a 256 by 192 view, with
fixed surrounding context. The existing intensity/edge features and 3-NN then
process that view. No chord labels or predictions determine the transform.

There are four distinct anchor sets: one shared across all three Andy lessons,
and one for each original Will recording. Will anchors are reused unchanged
across all three strum segments of their original. Anchors were selected from
the first sampled frame, visually checked, and frozen before scoring. No
post-result anchor or output-window search was performed. The exact geometry
is in `data/online_pilot/protocol_v3.json`.

This is an assisted, static alignment experiment, not automatic localization or
tracking. Approximate anchors, camera motion, nonplanar fingers, occlusion,
lighting, and resampling remain limitations. The aligned window also changes
context and scale relative to the rectangular crop, so the result evaluates the
whole normalization procedure; it does not isolate rotation correction alone.
The decrease rejects this implementation and these fixed settings, not every
possible use of fretboard alignment.

`alignment_audit.jpg` shows all interval-start crop/aligned pairs.
`comparison.jpg` gives a smaller, aspect-preserving view of all three chords
from both instructors. Source photographs are Andy Stocks Guitar School
(archive-listed public-domain dedication) and user-provided Will Sanz footage.
No new online media was acquired or published in this iteration.

## Next steps in order

1. **Review data before another model change.** Have a second group member check
   the 76 sampled frames, filename/tutorial labels, and the four anchor sets.
   Flag ambiguous or hidden geometry explicitly. Any corrected labels or
   intervals become a separate version, with the original results retained.
   Deliverable: a reviewed label/geometry ledger and a short failure summary.

2. **Add two instructors covering every pilot chord.** Curate online footage
   for C, D, and G from each, with multiple independent recordings where
   available. Keep all cuts and frames of an original together; exclude diagrams
   and titles from inputs. Record timestamps, original source, instructor,
   labels, attribution, and reuse terms. Use Andy plus one new instructor for
   training, Will for development, and the other new instructor for a final
   evaluation reserved from model selection. Annotate using source evidence,
   not model predictions. A few thousand adjacent frames are not a substitute
   for these independent sources.

3. **Test one representation change on the stronger dataset.** Start with the
   unaligned baseline. A small gradient-orientation descriptor comparison is a
   reasonable next hypothesis because raw intensities remain sensitive to
   appearance. Keep 3-NN, splits, sampling, and metrics fixed. Predeclare the
   comparison; record accuracy, macro F1, every class, original-recording
   majority accuracy, and the background control. Require improvement over
   constant-label/background controls without abandoning a chord before
   expanding the scope. Do not implement several methods and report only the
   winner. Alignment stays an unsuccessful ablation unless new evidence
   independently justifies revisiting it.

4. **Evaluate the actual output only after static recognition is credible.**
   Label continuous C/D/G progressions, then compare raw predictions with one
   causal smoother using false switches and switch delay as well as accuracy.
   Add Am/Em only when similarly labeled independent sources are ready. Keep
   stored reference fingerings separate from claims about exact played tabs.
   Run the reserved final evaluation once after selecting the design, then
   assemble the demo and report with successful and failed iterations.

Bring this negative result and the narrower data plan to the TA now. The Ed post
requires evaluated, evidence-based changes, not a predetermined sequence of new
features. If the next controlled representation comparison still fails, keep the
demonstration explicitly limited to a consistent-view lesson setup rather than
claiming general transcription. Exact note tablature, solos, occlusion recovery,
automatic detection, and audio fusion remain outside the immediate scope.

## Reproduction and checks

From the repository root, choose a new output directory:

```sh
python online_experiment.py --protocol data/online_pilot/protocol_v3.json --output scratch/alignment_recheck
python -m unittest discover -s tests -v
```

All 33 tests passed; `test_run.txt` retains the output. New checks cover identity
alignment, skewed-corner mapping, invalid/crossed/nonfinite geometry, and missing
anchors. This run also checks original source hashes and source separation.
`metrics.json`, `predictions.csv`, and `sample_manifest.json` retain all results.
The same small, previously inspected development benchmark is reused; no blind
test or statistical significance claim is made. The old C tutorial decoder
warning remains a recorded source caveat.

Codex implemented this experiment, manually estimated the anchors from images,
ran the comparisons and tests, and drafted the analysis and proposed plan.
No default model, previous experiment, proposal, GitHub state, or course
submission was changed by this iteration.
