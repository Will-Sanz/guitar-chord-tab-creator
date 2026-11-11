# TA edge/line comparison — November 11, 2026

Written before fitting or scoring new candidates. Target: compare all eight existing
chords, then add **F only**, making nine chords plus unknown. Preserve old artifacts.

1. Reuse the hash-verified model-7 teaching corpus and its existing splits. Keep
   Good Guitarist, Marty, the original tutorials, Will frames and HF photos out of
   fitting and parameter selection. These are exposed development checks, not blind
   tests. Keep all examples, with no post-score source exclusions.
2. Compare Canny (Gaussian blur, thresholds 50/150) and official pretrained
   PiDiNet table5 (normalized RGB, final sigmoid output, fixed threshold .3).
   Both feed probabilistic Hough line fitting. Minimum length .06 image diagonal,
   gap .025 diagonal, vote threshold .07 diagonal. Merge collinear neighbors
   within 8 degrees, .012 diagonal perpendicular distance and .04 diagonal gap.
   Rank by .5 normalized length + .4 edge support + .1 center proximity; remove
   the lowest floor(10% of merged segments). Rasterize retained fitted lines.
   Hough is the TA's offered alternative to iterative RANSAC, not a claim to test both.
3. Cache frozen ImageNet MobileNetV2 embeddings for RGB and the two line rasters.
   Fit matched weighted classifiers for RGB, each line-only branch, and each
   RGB+line branch. Select regularization from .1/1/10 solely on held-out
   JustinGuitar training-source examples. Refit on all training examples before
   scoring. Also report the retained model 7 without altering it.
4. If this fails broad improvement, make one bounded nine-chord RGB follow-up:
   restore existing explicit source_chord=F labels (previously unknown), retain
   source splits, and use existing annotated F photos from training only. Compare
   ImageNet and model-7 frozen representations, then at most one short full-network
   fine-tune with source/class/capture balancing. Validation chooses parameters;
   historical comparisons do not tune them. The bounded fine-tune uses at most
   six epochs starting from ImageNet, then refits the selected epoch count on all
   training data. Owen's explicitly audited F-as-other teaching window is also
   restored to F. No open-ended model sweep or paid GPU.
5. Website promotion requires improvement in mean source-level balanced accuracy
   over retained model 7 on Good Guitarist/Marty/released performer, no decline
   in their aggregate ordinary accuracy, no previously detected chord lost entirely
   on either teaching source, and F recall of at least 50% on reserved released
   performer holds plus at least one of the two reserved F photographs.
   Report every source separately, including Will/HF regression checks. These gates
   support a prototype decision, not a claim of population-level generalization.

Save hashes, fitted weights, confusion matrices, every prediction, timings and
visual line overlays. Never publish raw restricted source images. Gallery stays
ignored locally. Publish code and aggregate evidence on GitHub. Update the demo
only if the promotion gate passes; otherwise document the failed experiment and
the measured next step. Training runs in a process, not repeated agent calls.
