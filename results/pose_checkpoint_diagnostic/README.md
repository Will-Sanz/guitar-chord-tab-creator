# Frozen assignment checkpoint versus MediaPipe

November 7, 2026. **The frozen assignment checkpoint did not help in this setup.**
It returns coordinates more often, but its fingertip placement is substantially
worse than MediaPipe against the same provisional visual references. Do not
replace the current chord pipeline or describe this as a chord-accuracy gain.

## Fixed comparison

We selected 24 existing project frames before either model ran: two timestamps
per G/C/D chord for Andy Stocks, Justin Sandercoe, Tony Valley and Will Sanz.
Selection takes the 25% and 75% ordinal positions within each creator/chord cell
of the existing V7 manifest. These are correlated development frames, not a new
blind test. Reserved MB and GuiFiR evaluation media remain unused.

Two AI annotators marked manual hand boxes and only identifiable visible wrists
and fingertips. A second agent independently reviewed each of the 24 raw images
before inference. Three ambiguous wrist labels were removed before freezing:
f127, f133 and f091. The resulting references contain **62 fingertips and five
approximate wrist centers**. They are provisional AI annotations, not human
ground truth. Retained Tony wrist centers have roughly 10–20 pixels uncertainty.
Fingertip counts are reported separately so those wrists cannot obscure the result.

Most endpoint references come from Andy/Justin: 54/62 tips. Tony contributes two
and Will six. Only the 12 Andy/Justin frames have enough visible references for
the predeclared frame-level reference criterion. All other frames stay in the
coverage and point ledgers, with frame-level adequacy marked unscorable.

Each hand box becomes a square with 1.25x context, matching the assignment's crop
geometry. Both methods see the same physical field. The checkpoint receives a
direct bilinear 112x112 RGB crop with its original ImageNet normalization.
Primary MediaPipe receives a 448x448 crop of that field. A predeclared secondary
MediaPipe check uses the **identical 112x112 pixels** seen by the checkpoint.
No fine-tuning, threshold search, orientation search, visibility masking or
chord-classifier changes occurred. MediaPipe uses the existing IMAGE defaults
and largest-hand selection. No multiple-hand cases occurred.

## Results

A fingertip hit means its error is at most 10% of the unexpanded hand-box longest
side. MediaPipe non-detections count as misses, rather than disappearing from
the denominator. Both models use the same 62 fingertip references.

| Method | Frames with output /24 | Fingertip hits /62 | Hits at looser 20% tolerance /62 | Frames passing visible-point criterion /12 |
| --- | ---: | ---: | ---: | ---: |
| Assignment U-Net, frozen |24|4 (6.5%)|12 (19.4%)|0|
| MediaPipe 448, primary |12|21 (33.9%)|29 (46.8%)|3|
| MediaPipe 112, same-pixel control |17|22 (35.5%)|34 (54.8%)|3|

The frame criterion requires at least three visible references including two
fingertips, with at least 75% of those references inside the 10% tolerance. Twelve
frames are unscorable for this criterion. U-Net's 24 outputs are not 24 usable
poses. MediaPipe's three adequate poses are all G frames; this does not establish
a useful G/C/D geometry recognizer either.

Across all 67 wrist/tip references, 10% hits are U-Net 5/67, MediaPipe 448 21/67,
and MediaPipe 112 22/67. Conditional median fingertip errors are 36.3%, 15.2% and
13.5% of hand-box size, respectively, **but have different denominators**: 62, 47,
and 54 points with outputs. Use the miss-inclusive hit rates for the comparison.

On Will's six frames, the frozen U-Net misses all six visible thumb tips even at
the looser 20% tolerance. MediaPipe 448 also misses all six, while the 112 control
gets one. Other fingertip endpoints in those views were too ambiguous to score;
we cannot evaluate their full geometry from these references.

## Visual review and decision

![Known Will G frame, visible reference and two model outputs](will_G_comparison.png)

Left: the only unambiguous visible reference in this frame is thumb tip 4.
Center: the checkpoint's 21 outputs are shown without a ground-truth visibility
mask. Right: primary MediaPipe has no detection. This example illustrates the
failure; the full 24-frame numeric record determines the result.

`make_review.py` renders all 24 triptychs and four creator contact sheets under
ignored `scratch/pose_checkpoint_diagnostic/overlays/`. All were visually reviewed.
Third-party tutorial images remain local. The included preview uses Will's footage.

**Decision: reject this frozen checkpoint as an improvement.** More frequent
coordinates do not compensate for incorrect finger identity and placement.
This test does not isolate whether training quality, viewpoint differences,
occlusion or another factor caused the failure. No in-domain retraining or
assignment-validation forward control was added after seeing the result.

The next useful geometry step is human review of visible contacts and a clearer
recording condition, followed by a small labeled guitar-joint feasibility study
if the contacts can be observed. Keep the existing V5 appearance reference.
Do not add a chord classifier on these failed U-Net coordinates or count this
as a measured improvement to the old 40-frame chord benchmark.

## Integrity and reproduction

- Setup and selection were committed as `55ff100` before inference. Reviewed
  boxes/references and exact model inputs were committed as `bb1e3ba` before
  either forward pass. All settings and references remain unchanged after scoring.
- `independent_audit.json` recomputes every error, hit and adequacy flag using an
  independent implementation without importing `run.py`. Values agree within
  1e-12. It independently verifies source frames, review canvases, 48 input crops,
  affine mapping, IDs and frozen hashes. Notebook joint order matches MediaPipe.
- `assignment_unchanged.json` verifies notebook/helper/checkpoint SHA256 hashes
  and all **25,221 assignment file paths, sizes and modification times** unchanged.
  This experiment did not execute the notebook. Only its two model class
  definitions and frozen weights were loaded into a separate process with
  bytecode writing disabled. No package installation or training occurred.
- `run.py self-check` checks crop geometry, inverse coordinates, tolerance
  boundaries and no-detection penalties. The normal application code is unchanged.

The assignment checkpoint stays in its original directory and is not copied or
redistributed. Exact source/model/input hashes are in `procedure.json` and
`frozen_inputs.json`. `references_frozen.json`, both original annotation ledgers,
the review record, predictions and point-level errors are retained.

On this workspace, `run.py` has separate `crops`, `unet`, `mediapipe`, `score` and
`unchanged` stages. The U-Net stage uses the already installed assignment Python;
the others use the project's `.venv`. Each stage refuses to overwrite its saved
output. To replay into fresh outputs with the existing frozen crops, copy
`run.py`, `procedure.json`, `references_frozen.json` and `frozen_inputs.json` into
a new sibling folder under `results/`, then invoke its `unet`, `mediapipe` and
`score` stages. No assignment files need modification. A fresh machine also needs
the original videos, class checkpoint and reconstructed review/input crops.

## Attribution and limitations

The U-Net architecture/checkpoint comes from the completed CIS 5810 Project 7
assignment and its Ego-Exo4D hand-pose training subset. MediaPipe Hands and
OpenCV provide the comparison detector and image operations. Tutorial provenance
is retained in `data/online_pilot/protocol_v7.json`; demo footage belongs to Will.

Codex and its agents wrote the experiment code, selected frames deterministically,
visually annotated and reviewed provisional references, ran the fixed comparison,
independently audited it and drafted this report. Generated code and prose were
used directly. Human reference verification, fine-tuning, automatic localization,
continuous-video behavior and downstream chord-accuracy improvement remain untested.
