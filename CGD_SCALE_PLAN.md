# Scale the C/G/D process to nine chords — November 12, 2026

**Latest execution:** [our two-stage joint marker detector](results/nine_goal_2026_11_11/finger_string_fret_2026_11_12/README.md) improves validation finger F1 .709→.741 but scores5/27, matching the old-detector chord control. Twelve local epochs, rejected; website unchanged. String-scale localization remains weak even after refinement.

The target remains >90% on a balanced nine-chord test with held-out performers, followed by website promotion only after regression and browser checks. Vision only; no author contact or Roboflow account. The target is not achieved.

## What actually improved C/G/D

The successful [hybrid RBF report](results/joint_hybrid_2026_11_09/rbf3_report.md) used 21 predicted hand joints, 220 normalized 2D distances/bends, 220 gated 3D distances/bends, and a missing-world flag. A Gaussian RBF classifier used class/corpus/capture-group weighting. Whole-instructor training folds selected gamma 0.25 and regularization 1. The three-way head omitted explicit other-chord negatives; missing detections and low scores still produced unknown. A separate validation-selected safeguard protected existing G/D correct cases.

Raw results were 39/40 Will frames and 25/30 tutorial holds. These are exposed, source-specific development results, not a nine-chord website accuracy claim. The raw model also lost some HF-photo C cases; preserve that limitation.

## Transfer audit performed today

The earlier nine-chord pose experiment used Gaussian RBF too, but fixed gamma 1, included a tenth unknown output, and did not repeat the old whole-instructor selection procedure. Its best result was 9/27.

Today's frozen comparison uses the same cached 441D features and all 27 development holds. The predeclared primary copies gamma 0.25 / regularization 1 into a nine-target head. It scores 5/27; controls with gamma 1 or an explicit unknown head also score 5/27. Raw argmax is only 9/27 for the primary, so abstention alone does not explain the failure. No cases were relabeled or removed.

The ORIGINAL frozen C/G/D head scores 8/9 on just the C/G/D subset of those same development performers. That subset result cannot be called overall nine-chord accuracy. It shows why replacing the strong specialist with one larger head needs a regression guard.

Exact declarations, hashes, per-chord scores and predictions: [transfer evidence](results/nine_goal_2026_11_11/pose_cgd_transfer_2026_11_12/results.json), [original C/G/D control](results/nine_goal_2026_11_11/pose_cgd_transfer_2026_11_12/original_cgd_control.json).

## Execution update

The selection, specialist/router and failure-audit steps below were completed without improving the nine-chord control. Routed variants score 7–9/27; a released MIT CNN 4/27. The authorized approximate outer-string pilot stays 5/10 for E/Am; exact nut/third-fret calibration remains untested. [Results, published-model research and next decision](results/nine_goal_2026_11_11/RESEARCH_AND_SPECIALISTS_2026_11_12.md). Final testing and website promotion remain gated on an improving candidate.

## Original experiment order

1. **Repeat the successful selection process on the reviewed training data.** Add joint features for the recently reviewed licensed examples using consistent preprocessing. Hold out each known instructor's complete captures during selection; keep sibling frames together and balance class/source/hold influence. Anonymous photo identities remain an explicit limitation. Freeze settings before the 27-hold development comparison.
2. **Preserve C/G/D as a specialist.** Use training-fold confusion patterns to choose small joint-based classifiers for the remaining chords and a router. Select routing/abstention on held-instructor training predictions, not by memorizing the 27 development cases. Compare a router against a single nine-way head. Count routing errors in overall accuracy and require C/G/D preservation on existing benchmarks; do not force C/G/D predictions onto the other six chords.
3. **Audit the actual failure mechanism.** Overlay predicted joints for confused pairs and distinguish failed landmarks, ambiguous hand geometry and label/crop mistakes. If joint shape cannot distinguish a pair, add measured nut/fretboard position or visible fingertip/string evidence for that pair. Do not claim estimated joints are verified string contacts. Titles alone are insufficient labels: today's previous data audit caught a third-fret G barre proposed as F.
4. **Verify the complete nine-chord system.** Report all nine per-chord recalls and equal supports, including missing detections/unknowns. Freeze a promising candidate, then declare a fresh balanced performer test before inference. Only a verified >90% result plus historical regression and actual browser-policy/parity checks permits a website update.

Start with cached features and small CPU fits. No additional image-network training, paid compute or new media acquisition is needed for the initial specialist/routing comparison. Larger data acquisition is conditional on a specific diagnosed coverage gap; this plan does not guarantee >90%.
