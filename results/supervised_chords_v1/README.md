# Supervised C/G/D pilot: bounded cycle complete, performance target unmet

The initial and corrected fine-tuned candidates both recognize **17/30 external-development holds and 0/10 C holds**. Macro F1 changes from **.452 to .450** after the reviewed framing correction. Both fail the frozen numerical gates. No neural candidate is promoted; V5 remains the tutorial reference and the original five-class default is unchanged. This is a negative experiment with runnable code and preserved evidence, not a reliable three-class product.

The correction improves internal validation but does not fix cross-instructor recognition. Its old Will result improves to 14/40 frames solely by predicting D on every frame, exactly matching constant D. Neither that number nor the all-D runtime clip establishes useful three-class recognition. The bounded pilot stops here; no additional architecture/seed search or second correction was run.

## Data and fixed experiment

- Training: 51 reformed holds / 102 frames from Tom Godfrey (15), Hal Stead (15), Tony Valley (12) and Dave Ruchpaul (9), 17 holds/class. The 60-hold target was amended with review before training; see DATA_AMENDMENT.md.
- External development: 30 holds / 60 frames from Jo Bywater and Megan Lesle, five holds/class/person. One original lesson per instructor; instructor and source grouping coincide. Whole instructors stay in one split.
- Secondary regression: the previously exposed 40 Will frames from nine derived clips / three originals. These are correlated frames, not 40 independent holds.
- Two frames sample each stable primary hold, after visible release/reformation evidence. Teacher labels plus independent AI review are provisional; human/voicing validation remains outstanding. Same-lesson holds remain correlated.
- Text-free setup-level crops, RGB aspect-fit/pad to 224 pixels, ImageNet normalization; MobileNetV2 V1 with a three-logit head. No initial augmentation, smoothing or score rejection. Fixed BatchNorm; only final backbone blocks and the head fine-tuned.
- Whole-training-instructor validation selects head 10/20/30 and fine-tune 5/10/15 epochs; all four training instructors are then refitted. Exact loss weights balance instructor/class/hold/frame. All models and controls use matched inputs.
- All eligible inputs remain in coverage/error denominators. Supported-class output coverage is 100%; unknown/unsupported/transition behavior is not established. MB and GuiFiR evaluation remain untouched.

## What the single correction changed

[CORRECTION_PLAN.md](CORRECTION_PLAN.md), [CROP_CHANGES.md](CROP_CHANGES.md) and the final independent freeze record were committed/pushed as `36e7060` before fit. Seven of eight shared hand setups change: 148/162 primary hand inputs. Six Dave close-up context inputs also change to remove a thumb fragment; all 196 other contexts and all 40 secondary inputs remain byte-identical. Labels, source bytes, timestamps, IDs and counts remain fixed. The same code, seed 581, pretrained weights, optimizer and selection grid are reused.

The first AI review missed thumb clipping in Dave practice/close-up fields and a thumb sliver in the original close-up context. Original results remain measurements of those imperfect inputs, with these policy deviations disclosed; nothing was retroactively relabeled or overwritten. Unscored crop drafts v3/v4 exposed the geometry conflict; final v5 repairs both close-up fields. This is one framing/visibility intervention, not an isolated hand-scale causal test. Tony wide remains low resolution, and a source graphic still hides some Dave D contacts.

## Primary equal-hold results

| Method | Initial correct /30 | Initial F1 | Corrected correct /30 | Corrected F1 | Corrected C /10 | G /10 | D /10 |
|---|---:|---:|---:|---:|---:|---:|---:|
|appearance_hand|9|0.240|13|0.441|3|5|5|
|hand_frozen|19|0.556|18|0.479|0|8|10|
|hand_finetuned|17|0.452|17|0.450|0|7|10|
|appearance_context|10|0.167|9|0.154|0|9|0|
|context_frozen|10|0.267|10|0.267|5|0|5|
|context_finetuned|10|0.267|9|0.221|0|7|2|
|constant_C|10|0.167|10|0.167|10|0|0|
|constant_G|10|0.167|10|0.167|0|10|0|
|constant_D|10|0.167|10|0.167|0|0|10|

### Each corrected external instructor

| Method | Instructor | Correct /15 | F1 | C /5 | G /5 | D /5 |
|---|---|---:|---:|---:|---:|---:|
|appearance_hand|jo_bywater|3|0.198|0|2|1|
|appearance_hand|megan_lesle|10|0.667|3|3|4|
|hand_frozen|jo_bywater|8|0.446|0|3|5|
|hand_frozen|megan_lesle|10|0.556|0|5|5|
|hand_finetuned|jo_bywater|7|0.376|0|2|5|
|hand_finetuned|megan_lesle|10|0.556|0|5|5|
|appearance_context|jo_bywater|4|0.140|0|4|0|
|appearance_context|megan_lesle|5|0.167|0|5|0|
|context_frozen|jo_bywater|5|0.167|5|0|0|
|context_frozen|megan_lesle|5|0.167|0|0|5|
|context_finetuned|jo_bywater|4|0.216|0|2|2|
|context_finetuned|megan_lesle|5|0.167|0|5|0|
|constant_C|jo_bywater|5|0.167|5|0|0|
|constant_C|megan_lesle|5|0.167|5|0|0|
|constant_G|jo_bywater|5|0.167|0|5|0|
|constant_G|megan_lesle|5|0.167|0|5|0|
|constant_D|jo_bywater|5|0.167|0|0|5|
|constant_D|megan_lesle|5|0.167|0|0|5|

The corrected fine-tuned model sends all five Jo C holds to D and all five Megan C holds to G. It recognizes two Jo G holds and all five Megan G holds; all ten D holds are correct. Three fine-tuned hold labels change: Jo G03 improves D→G, Jo G04 regresses G→D, and Megan C05 changes wrong D→wrong G. The one fixed hold is offset by one new error. Confusion matrices and all per-source/per-instructor frame and hold metrics remain in the linked JSON/CSV records.

### Frame results, kept separate from hold evidence

| Method | Initial external correct / 60 | F1 | Corrected external correct / 60 | F1 | Initial Will correct /40 | F1 | Corrected Will correct /40 | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|appearance_hand|19|0.252|26|0.427|3|0.053|9|0.204|
|hand_frozen|38|0.555|35|0.465|7|0.109|8|0.111|
|hand_finetuned|35|0.466|35|0.465|6|0.087|14|0.173|
|appearance_context|20|0.167|18|0.154|15|0.256|15|0.256|
|context_frozen|20|0.267|20|0.267|27|0.541|19|0.374|
|context_finetuned|20|0.267|19|0.238|27|0.545|24|0.488|
|constant_C|20|0.167|20|0.167|13|0.164|13|0.164|
|constant_G|20|0.167|20|0.167|13|0.164|13|0.164|
|constant_D|20|0.167|20|0.167|14|0.173|14|0.173|

V5 remains 17/40 (F1 .315) on the historical Will benchmark, using different, older training data. It has not been scored on the new external set. Do not call this a matched-data win over the new networks. Strong secondary context results warn about nuisance correlations; these controls do not identify a physical cause.

## Selection, gates and decision

| Run / input | Head epochs | Fine-tune epochs | Selected frozen CV F1 | Selected fine-tuned CV F1 |
|---|---:|---:|---:|---:|
|initial / hand|10|5|0.526|0.690|
|initial / context|30|15|0.308|0.372|
|crop / hand|20|10|0.637|0.742|
|crop / context|30|15|0.310|0.372|

Initial fitting took 1,405.51 seconds (23.43 elapsed minutes); correction took 1,203.50 seconds (20.06 minutes), local CPU/four threads. Internal hand CV rises .690→.742 after correction, but external fine-tuned F1 does not improve. All candidate epoch predictions/losses and selected budgets are retained.

Promotion requires macro F1 ≥ .60 and every class recall ≥ .50 both aggregate and on EACH development instructor, ≥ .05 aggregate F1 advantage over EVERY matched control, and a strict per-instructor advantage over each control. The initial candidate would also need seed 582 confirmation at fixed selected budgets. Both candidates fail numerical gates, so no confirmation seed was run. Separately, the correction is already exposed development and cannot promote under the preregistered policy even if numerical gates had passed. The course does not prescribe these numerical thresholds.

## Runtime, review and reproduction

- [Retained V5 full demo](retained_v5_demo/tutorial_transfer_demo.mp4): 195 decoded frames, G/C/D edited montage, 6.52 seconds with playback audio. Mistakes are retained; this is not a continuous transition test.
- [Initial neural D clip](initial_neural_demo/annotated.mp4): 74 frames, 62 G / 12 D predictions. [Corrected neural D clip](crop_neural_demo/annotated.mp4): 74 frames, all D. These verify actual checkpoint loading, preprocessing, video/prediction/timeline/reference-tab exports, not unseen recognition. Video neural scores are explicitly uncalibrated max-softmax.
- The legacy five-class `.npz` path and default remain unchanged; experimental `.pt` inference is opt-in. Stored fingerings are reference examples, not recovered played voicings. No webcam, automatic hand localization or real-time guarantee is claimed.
- Independent AI review reconstructed inputs, recomputed all nine methods and every CV selection, and checked model/runtime artifacts. Review records preserve its initial visual misses and subsequent repairs; human ground truth is still absent.
- Ordinary CI: 60 tests, three Torch-only skips; separate CPU Torch suite: eight tests. The gate self-check also runs in CI. These test software behavior; they cannot establish label truth or useful model accuracy.
- Assignment guard: all 25,221 paths/sizes/mtimes and six critical hashes match baseline. No assignment notebook cells/helpers/checkpoints were used; its packages were not modified. Metadata checks are not full content hashes of every dataset image.
- [REPRODUCE.md](REPRODUCE.md) records source downloads, exact hashes, environments and new-directory commands for extraction, fit, all scoring, gates and runtime. Full pretrained/backbone and each fitted checkpoint identity are saved. Fresh pinned-environment installation was not locally tested; CI compatibility is not bitwise numerical reproduction.
- [Native TA deck](https://docs.google.com/presentation/d/1ytbJ5vNAJ8ksT4Nw1iVTQBi-fNrgWbCwiEgx6BhDUFA/edit), [PDF snapshot](ta_deck.pdf) and [TA brief](../../TA_CHECKIN.md) present the current conclusions. The previous PDF/ZIP remain explicitly historical. The separate failed assignment-pose comparison is not this chord model.

## Evidence index and next hypothesis

Initial: [metrics](initial_external/metrics.json), [predictions](initial_external/predictions.csv), [verdict](initial_verdict.json), [initial result](INITIAL_RESULT.md). Corrected: [metrics](crop_external/metrics.json), [predictions](crop_external/predictions.csv), [secondary metrics](crop_secondary/metrics.json), [verdict](crop_verdict.json). [Ledger](LEDGER.md) links the pre-fit decisions, freezes and reviews. Historical proposal statuses such as “pending” are preserved byte-for-byte; separate final approval records supersede them. Raw tutorials/crops remain local, outside redistributed deliverables.

Next hypothesis: visibility/viewpoint variation and intended-versus-visible fingering uncertainty may limit transfer. This pilot does not isolate the cause. First obtain guitarist review and define a usable recording condition; then acquire more independent people/holds and preregister a new representation/data comparison with untouched evaluation. Do not keep tuning the same two exposed instructors or spend the MB reserve to rescue this result. Unsupported chords, transitions, occlusion and calibrated abstention require separate product evaluation.

Codex and its subagents performed source search/selection, visual review, implementation, tests, experiments, independent recalculation and document/deck drafting. Generated code/text were used directly. Will supplied the recorded clips; proposed future team duties are not completed contribution claims. Human review remains necessary. Failed experiments are evidence, not automatic grading credit.
