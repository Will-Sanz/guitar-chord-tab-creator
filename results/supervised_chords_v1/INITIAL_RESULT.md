# Initial supervised ladder: promotion gate failed

The initial candidate recognizes 17/30 external holds, macro F1 .452. It misses all 10 C holds. The matched frozen-backbone head is stronger at 19/30 and .556; neither solves all three classes. No model is promoted. The retained V5 reference and legacy five-class default are unchanged.

External development is now EXPOSED. Any corrective comparison on these same 30 holds is development-only and cannot replace V5 under the frozen policy. MB and GuiFiR evaluation remain untouched.

| Method | Correct holds /30 | Macro F1 | C correct /10 | G correct /10 | D correct /10 |
|---|---:|---:|---:|---:|---:|
|hand_frozen|19|0.556|1|8|10|
|hand_finetuned|17|0.452|0|7|10|
|appearance_hand|9|0.240|0|4|5|
|context_frozen|10|0.267|5|0|5|
|context_finetuned|10|0.267|0|5|5|
|appearance_context|10|0.167|0|10|0|
|constant_C|10|0.167|10|0|0|
|constant_G|10|0.167|0|10|0|
|constant_D|10|0.167|0|0|10|

## Each external instructor

| Method | Instructor | Correct /15 | Macro F1 | C /5 | G /5 | D /5 |
|---|---|---:|---:|---:|---:|---:|
|appearance_hand|jo_bywater|4|0.201|0|3|1|
|appearance_hand|megan_lesle|5|0.240|0|1|4|
|hand_frozen|jo_bywater|9|0.481|0|4|5|
|hand_frozen|megan_lesle|10|0.634|1|4|5|
|hand_finetuned|jo_bywater|7|0.376|0|2|5|
|hand_finetuned|megan_lesle|10|0.541|0|5|5|
|context_frozen|jo_bywater|5|0.167|5|0|0|
|context_frozen|megan_lesle|5|0.167|0|0|5|
|context_finetuned|jo_bywater|5|0.167|0|5|0|
|context_finetuned|megan_lesle|5|0.167|0|0|5|

## Selection and limits

Hand: 10 frozen-head epochs then 5 fine-tuning epochs. Context: 30 then 15. Selection used whole-instructor validation inside the four-instructor training pool, then refitted all training holds. The hand internal macro F1 improves from .526 frozen to .690 fine-tuned; that internal result does not transfer to these external instructors. Full CV rows/budgets are retained in initial_fit/. Training took 1,405.51 seconds on local CPU.

Primary evaluation uses 30 reformed holds from two instructors (five/class/person); 60 frame results are secondary detail. All intended inputs remain; no rejection or smoothing is used. Output coverage is 100% for these supported-class samples and says nothing about unsupported chords. Teaching labels plus independent AI review are provisional, not human/acoustic ground truth. The same-source performances remain correlated.

On the previously exposed 40 Will frames, hand fine-tuning gets 6/40 (F1 .087), frozen 7/40 (.109), and matched appearance 3/40 (.053). Neural context controls get 27/40. The previously selected V5 gets 17/40 on its older training data. These are secondary regression figures, not a new selection target or clean old-versus-new causal comparison. The strong context result warns of nuisance correlations and does not isolate a physical cause.

This comparison rejects the initial recipe as a promotable model. It does not show supervised learning can never work. Independent result recomputation and bounded corrective planning are recorded separately under review/. No corrective scores existed when this initial report was written.

## Post-score input-review finding

The second error-focused review found that the initial Dave practice G crop at
554 seconds clips the visible thumb at its top boundary. The original pre-score
AI review missed this. Initial numbers remain the measured result of those exact
inputs, but this is a deviation from the intended complete-hand input policy.
It further prevents promotion and limits interpretation; neither labels nor saved
inputs are retroactively changed. The bounded framing correction must repair this
setup for every chord and rerun the matched ladder. See the independent
`review/initial_results_and_correction_recommendation.json`.

Canonical correction preflight then exposed a second original limitation: Dave's
close-up G thumb crosses the original hand top boundary, and a blurred sliver
enters the original context crop. Thus the initial context field was not entirely
free of fretting-hand pixels. The first AI review missed this too. Initial inputs
and predictions remain untouched. The final framing correction repairs both
Dave close-up ROIs, repeats all controls, and explicitly abandons a pure hand-crop
causal claim. The source graphic still obscures some D contacts that cropping
cannot recover. See `CORRECTION_PLAN.md` and `review/correction_v5_plan_approval.json`.
