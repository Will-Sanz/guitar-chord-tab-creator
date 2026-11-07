# Bounded correction 1: repair hand/context framing and visibility

Written after initial external exposure and independent result recomputation,
before corrected training/scoring. This is the single planned corrective
comparison, not an architecture or parameter search.

## Evidence and hypothesis
The first fine-tuned hand model misses all 10 external C holds and regresses from
the frozen head (.556 to .452 macro F1), despite better internal validation
(.526 to .690). Jo C is sent to D; Megan C is mostly sent to G. Primary context
controls predict largely by instructor. The old Will context result is stronger
than the hand result. These findings support investigating remaining framing /
source dependence, but do not isolate lighting, viewpoint or background as cause.

Visual error review finds considerable room, forearm and headstock area in some
224-pixel model fields. Relevant hand/first-fret detail may be too small. It also
found a missed initial input defect: Dave's practice G thumb at 554 seconds is
clipped by the original top boundary. Preserve and disclose that first-run
limitation; never revise its evidence after seeing scores.

Hypothesis: one fixed hand/first-frets ROI per existing camera setup,
with less irrelevant area where feasible and expansion where a thumb was clipped,
may improve transfer where visibility permits. This is a framing/visibility intervention, not an alignment
warp or a claim that larger crops always help.

## Fixed comparison
- Keep all 81 primary holds, labels, instructors, source files, timestamps and
  two sampled frames/hold. No new independent data, deletion or relabeling.
- Change only the shared hand ROI for a setup when necessary. It is identical
  across all that setup's chords. Preserve visible fingers, thumb, palm and first
  frets with a margin in changed crops. No text, diagrams, flips, warps or per-class crops.
- Keep already tight setups unchanged when no safe improvement is possible.
  Keep context ROIs unchanged except the Dave close-up repair explained below.
  Keep all old Will 40-frame regression crops unchanged.
- Freeze proposed ROIs and exact paired inputs after independent review, before
  fitting. Verify labels/order/source hashes are identical to the initial
  experiment; list every changed hand/context field explicitly. Context tensor
  bytes outside the six Dave close-up training frames must remain identical.
- Same MobileNetV2 V1 weights, seed 581, preprocessing, loss weights, optimizer,
  head/final-block architecture, frozen BatchNorm, internal instructor folds,
  epoch grids and selection rule. Refit all four instructors and score every arm
  on identical corrected inputs. Rerun all context arms; six changed training
  inputs mean their predictions are no longer expected to reproduce exactly.
- Repeat appearance and constant controls on the matched dataset. Report frame
  and equal-hold metrics, every class, both instructors and all misses.

## Decision boundary
The original promotion gates are unchanged. This external set was used for error
analysis and is already exposed. Even if numeric gates improve, this correction
is a provisional development candidate and cannot replace V5 under the frozen
policy. Do not run seed confirmation merely to search for a favorable result.
MB and GuiFiR evaluation remain untouched. Human/voicing verification remains
outstanding. After this comparison and its independent audit, conclude this
bounded pilot honestly; additional acquisition/training is a next experiment,
not an unbounded search in the current cycle.

## Pre-fit geometry constraint and amendment

Canonical extraction rejected proposed v3 before any corrected fit: the expanded
Dave close-up hand rectangle overlapped the fixed context rectangle. A reviewer
checked the original pixels: visible thumb starts around y57, but disjointness
would require a hand top at y61 or lower. Draft v4 kept that original hand crop;
closer inspection then confirmed a thumb sliver also entered the original context.
Both original input policies were imperfect. Neither v3 nor v4 was fitted/scored.

Final v5 restores Dave close-up hand top .14 and shortens its context bottom from
.17 to .12 (same horizontal bounds/top), leaving a gap and excluding the thumb.
Apply both setup ROIs across all close-up chords. This is one framing/visibility
intervention containing two related ROI repairs, NOT a pure hand-scale causal
test. Seven of eight hand setups change; Tony wide remains unchanged. Exactly six
Dave close-up context inputs change; all other context fields stay fixed. The
separate Dave practice thumb is restored too. The source graphic still hides
some Dave close-up D contacts; no crop can recover those pixels. All 81 holds
remain, with no labels/times/source changes or selective deletion.

Draft v3 and its superseded approval are preserved in correction_drafts/v3/ and
review/; local v4 is retained too. The reviewer also missed the rectangle
constraint in that initial approval; review/correction_geometry_finding.json
records this. Final v5 exact
inputs and amended plan require fresh approval before training. No software guard
is relaxed and no failed preflight is presented as a scored experiment.
