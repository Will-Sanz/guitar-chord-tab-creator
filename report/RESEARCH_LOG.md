# Research and experiment history

Current status — November 18, 2026
Latest completed experiments: November 12, 2026. All nine chords: G, C, D, A, E, Em, Am, Dm, F.
Deployed website: 15/27 (55.6%). Strongest unreleased image model: 17/27 (63.0%). Both use the same exposed balanced development set, three holds per chord from three known performers. No >90% result or fresh final test is claimed. Website inference remains vision-only; no later replacement qualified.
The older 68/80 score is source-specific and omits Em. Recent finger/string/fret, FreiHAND, RGB/geometry repair and targeted image-model experiments did not qualify. The website model remains unchanged.


[Live demo](https://guitar-chord-tab-creator.vercel.app) · [Detailed Google Doc](https://docs.google.com/document/d/1ip5qwj2XIlcdsgVCFGWnRH73giovuEPSHfQSSwpKh1Q/edit)

## Eight to nine chords and the TA edge approach

The original C/G/D baseline scored 39/40 repeated Will frames and 25/30 original tutorial holds. A user-directed source exclusion left 15/15 on one retained source; it was not a training improvement. Eight fitted expansion changes are recorded in PROJECT_STATUS.md; broader image training reached 75/80 on one source but failed E/Dm and omitted Em. The retained model 7 scored Marty 14/16 and Good Guitarist 9/16; centered model 8 regressed Marty to 4/16 and was rejected.
Canny and PiDiNet edges followed by Hough line fitting, merging/filtering and pruning did not beat the retained image head across sources. A full nine-chord replacement regressed other sources. The deployed F-only route preserved existing saved chord counts and improved a matched source from 57/80 to 68/80, including F 11/12. That source lacks Em; 85% is not overall nine-chord accuracy.
The balanced new-performer website audit scored 15/27 (55.6%), three holds per chord, F 0/3. A short adaptation scored 8/18 against the deployed model’s 12/18 on the then-reserved two-performer subset and was rejected. Those performers have since been exposed during development; this subset is no longer a fresh final test.

## Nine-chord image models and more training data

The initial ConvNeXt candidate scored 11/27; teaching-source training reached 16/27, and canonical alignment reached 17/27 (63.0%), the strongest unreleased image control. Native crops reached 16/27, a spatial head 7/27, contrastive training 16/27, grouped public photos 16/27, transformer fine-tuning 13/27 and minor/F-targeted training 15/27 with an equal ensemble at 16/27. Pose-only and frozen image-feature controls also failed to qualify.
The data expansion reviewed 33 F photo groups and admitted 477 licensed video fields from 48 holds across six known creators. Transition/released-hand fields and a nominal F example actually played at the third fret as G were excluded from training. Evaluation labels were not changed to improve scores. Native images, augmented views and nearby video fields are not independent performers. Anonymous photo identities remain unresolved.

## Scaling C/G/D, specialists and released weights

The matched nine-chord joint model scored 5/27 despite 8/9 on an original C/G/D subset. Source-routed specialists scored 7/27, board routing 8/27, neck variants 7/27 and pairwise specialists 9/27; direct forms and old regression guards also failed. Approximate manual string references left an E/Am diagnostic at 5/10. This was training-only, not an all-nine result or the precise nut/third-fret test.
A released pretrained visual CNN scored 4/27; its class mapping used training data only, but original pretraining performer identities were unknown. The recorded check could not retrieve the Albert hourglass weights. That is not evidence that no usable model exists. Research motivated explicit fingertip, string and fret localization, rather than another promotion of a failed chord head.

## Finger, string and fret training; FreiHAND transfer

Our own two-stage refinement trained for 12 local epochs in about six minutes. Photo finger validation F1 improved .709 to .741, and strict fingertip matches improved 26/169 to 39/169. Both matched nine-chord pipelines nevertheless scored 5/27, below website 15/27. Better approximate photo localization did not establish precise video string assignment.
The annotation audit identified a 1,749-image CC BY fingertip lead and a 926-image fret/string-intersection collection, but no usable anonymous guitar export was obtained. The user’s no-Roboflow preference remains in force. FreiHAND supplies generic 21-joint labels, not guitar contacts, strings, frets or chords.
A small FreiHAND test used 512 original training examples, three pretraining epochs plus two guitar epochs, against five guitar-only epochs from identical weights. Both scored 4/27. Strict photo fingertip recall improved 21.3% to 29.0%, but chord accuracy did not improve. Both arms took 136 seconds locally, with no paid compute. The official evaluation split remained unused; no missing visibility/contact labels were invented, and the download budget included failed attempts.

## Pipeline diagnosis and strongest-image repairs

The coordinate-only chord head fit 48/48 training holds but scored 4/27 on development (8/27 without its rejection rule). Photo localization gains had not been demonstrated on video, and geometry alone discarded useful RGB evidence. Reusing 2,991 existing known-chord fields yielded 6/27 for broader geometry and 10/27 with RGB. The stronger image control remained 17/27; a fixed blend regressed to 16/27. These failures do not establish a 60% ceiling.
The strongest image model’s per-chord counts, each out of three, are G 3, C 1, D 3, A 3, E 2, Em 2, Am 2, Dm 1, F 0. All F holds were confidently predicted as C; Dm confused with D/F. Narrow image correction heads, a 120-step targeted visual fine-tune (24 seconds locally), and one validation-equivalent calibration all remained 17/27. None changed any of the 135 frame labels. No website model was promoted.

## Current status, data decisions and evidence index

All nine target chords are G, C, D, A, E, Em, Am, Dm and F. Inference remains vision-only. The deployed model is retained MobileNetV2 model 7 plus the F-only route, at 15/27 on the exposed balanced development set; the strongest unreleased canonical ConvNeXt is 17/27. There is no verified >90% all-nine result.
All 27 development holds now have exposed results. They cover three known performers with three holds per chord; nearby frames and holds are correlated, and anonymous training-photo identities are unresolved. Neither score guarantees accuracy on arbitrary uploads. A future promoted replacement needs a declared balanced comparison and an untouched performer-level final check.
FretboardNet was not admitted because the recorded license was Unknown and performer mappings were unavailable; the user declined author contact. No author was contacted. No Roboflow login or audio-based inference was added. Training used local compute, with no paid cloud training. Raw private media and unreleased weights are not published in the website update.
The original 00–63 Google Doc tabs and dated November 9 report/PDF are preserved as historical records. The evidence index below covers every tracked result directory with a recorded decision, history, comparison or README. It includes failed, rejected and engineering/data investigations; its directory count is not a count of independent trained models.

## Complete evidence index

86 evidence directories; this is not a model-iteration count. Raw media stay private. Repository links require access to the private GitHub repository.

- [Separate audio reference, not visual accuracy](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/audio_reference_diagnostic/README.md) — `results/audio_reference_diagnostic`
- [Balanced nine-chord new-source pilot — November 11, 2026](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/balanced_nine_2026_11_11/README.md) — `results/balanced_nine_2026_11_11`
- [Eight-chord expansion: model changes 1–2 rejected](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/basic_chords_2026_11_09/README.md) — `results/basic_chords_2026_11_09`
- [Image + joint eight-chord corrective fit — rejected](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/basic_chords_rgb_2026_11_09/README.md) — `results/basic_chords_rgb_2026_11_09`
- [Model change 5 — broader photographs and full-network training](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/eight_chord_broad_2026_11_09/README.md) — `results/eight_chord_broad_2026_11_09`
- [Model 8 and the final new-source comparison](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/eight_chord_centered_2026_11_09/README.md) — `results/eight_chord_centered_2026_11_09`
- [Eight-chord neural fits: model changes 3 and 4](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/eight_chord_neural_2026_11_09/README.md) — `results/eight_chord_neural_2026_11_09`
- [Model changes 6 and 7 — explicit eight-chord teaching supervision](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/eight_chord_teachers_2026_11_09/README.md) — `results/eight_chord_teachers_2026_11_09`
- [finger fret 2026 11 08](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/finger_fret_2026_11_08/selection.json) — `results/finger_fret_2026_11_08`
- [assignment init](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/finger_fret_2026_11_08/assignment_init/history.json) — `results/finger_fret_2026_11_08/assignment_init`
- [random init](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/finger_fret_2026_11_08/random_init/history.json) — `results/finger_fret_2026_11_08/random_init`
- [finger fret full 2026 11 08](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/finger_fret_full_2026_11_08/history.json) — `results/finger_fret_full_2026_11_08`
- [finger fret mobile 2026 11 08](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/finger_fret_mobile_2026_11_08/history.json) — `results/finger_fret_mobile_2026_11_08`
- [finger fret named 2026 11 08](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/finger_fret_named_2026_11_08/history.json) — `results/finger_fret_named_2026_11_08`
- [finger fret named assignment 2026 11 08](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/finger_fret_named_assignment_2026_11_08/history.json) — `results/finger_fret_named_assignment_2026_11_08`
- [Finger / fretboard geometry results — November 8–9, 2026](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/finger_fret_progress_2026_11_08/README.md) — `results/finger_fret_progress_2026_11_08`
- [finger fret refine 2026 11 08](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/finger_fret_refine_2026_11_08/history.json) — `results/finger_fret_refine_2026_11_08`
- [finger fret spatial 2026 11 08](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/finger_fret_spatial_2026_11_08/history.json) — `results/finger_fret_spatial_2026_11_08`
- [GuiFiR uniform-reference control](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/guifir_geometry_2026_11_09/README.md) — `results/guifir_geometry_2026_11_09`
- [GuiFiR + pretrained joints: completed comparison](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/guifir_grid_geometry_2026_11_09/README.md) — `results/guifir_grid_geometry_2026_11_09`
- [Hugging Face C/G/D model trained — November 8, 2026](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/hf_chords_2026_11_08/README.md) — `results/hf_chords_2026_11_08`
- [fit](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/hf_chords_2026_11_08/fit/selection.json) — `results/hf_chords_2026_11_08/fit`
- [Source-label follow-up](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_C_source_audit_2026_11_09/README.md) — `results/joint_C_source_audit_2026_11_09`
- [Palm-affine joint normalization — rejected](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_affine_2026_11_09/README.md) — `results/joint_affine_2026_11_09`
- [augmented finger-relationship models](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_augmented_2026_11_09/README.md) — `results/joint_augmented_2026_11_09`
- [Initial paired joint/contact pilot](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_contact_2026_11_09/README.md) — `results/joint_contact_2026_11_09`
- [Joint/contact data search and C improvement test](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_contact_expanded_2026_11_09/README.md) — `results/joint_contact_expanded_2026_11_09`
- [Fixed-field fallback ablation](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_contact_field_2026_11_09/README.md) — `results/joint_contact_field_2026_11_09`
- [fingers_four finger-relationship models](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_fingers_four_2026_11_09/README.md) — `results/joint_fingers_four_2026_11_09`
- [fingers_three finger-relationship models](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_fingers_three_2026_11_09/README.md) — `results/joint_fingers_three_2026_11_09`
- [Joint-distance and finger-bend classifiers — completed](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_graph_2026_11_09/README.md) — `results/joint_graph_2026_11_09`
- [hybrid finger-relationship models](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_hybrid_2026_11_09/README.md) — `results/joint_hybrid_2026_11_09`
- [world finger-relationship models](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_world_2026_11_09/README.md) — `results/joint_world_2026_11_09`
- [Direct pretrained landmark-network probe — coverage gate passed](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_world_direct_2026_11_09/README.md) — `results/joint_world_direct_2026_11_09`
- [Pretrained3D hand-output availability — gate failed](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_world_probe_2026_11_09/README.md) — `results/joint_world_probe_2026_11_09`
- [Landmark detector context diagnostic](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/landmark_context_diagnostic/README.md) — `results/landmark_context_diagnostic`
- [Bounded model failure diagnostics](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/model_audit_diagnostics/README.md) — `results/model_audit_diagnostics`
- [Nine-chord improvement work, ongoing](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/README.md) — `results/nine_goal_2026_11_11`
- [Better annotation search — November 12, 2026](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/annotated_data_search_2026_11_12/README.md) — `results/nine_goal_2026_11_11/annotated_data_search_2026_11_12`
- [Why fingertip gains did not improve chords — November 12, 2026](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/chord_context_repair_2026_11_12/README.md) — `results/nine_goal_2026_11_11/chord_context_repair_2026_11_12`
- [contrastive](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/contrastive/decision.json) — `results/nine_goal_2026_11_11/contrastive`
- [convnext](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/convnext/decision.json) — `results/nine_goal_2026_11_11/convnext`
- [convnext aligned](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/convnext_aligned/decision.json) — `results/nine_goal_2026_11_11/convnext_aligned`
- [convnext minor f](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/convnext_minor_f/decision.json) — `results/nine_goal_2026_11_11/convnext_minor_f`
- [convnext public photos](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/convnext_public_photos/decision.json) — `results/nine_goal_2026_11_11/convnext_public_photos`
- [convnext teachers](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/convnext_teachers/decision.json) — `results/nine_goal_2026_11_11/convnext_teachers`
- [dino](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/dino/decision.json) — `results/nine_goal_2026_11_11/dino`
- [dino aligned](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/dino_aligned/decision.json) — `results/nine_goal_2026_11_11/dino_aligned`
- [dino finetuned](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/dino_finetuned/decision.json) — `results/nine_goal_2026_11_11/dino_finetuned`
- [Joint finger, string and fret detection experiment](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/finger_string_fret_2026_11_12/README.md) — `results/nine_goal_2026_11_11/finger_string_fret_2026_11_12`
- [Small FreiHAND transfer trial — November 12, 2026](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/freihand_pretrain_2026_11_12/README.md) — `results/nine_goal_2026_11_11/freihand_pretrain_2026_11_12`
- [manual neck pilot 2026 11 12](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/manual_neck_pilot_2026_11_12/declaration.json) — `results/nine_goal_2026_11_11/manual_neck_pilot_2026_11_12`
- [native preprocess](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/native_preprocess/results.json) — `results/nine_goal_2026_11_11/native_preprocess`
- [pair specialists 2026 11 12](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/pair_specialists_2026_11_12/decision.json) — `results/nine_goal_2026_11_11/pair_specialists_2026_11_12`
- [pose](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/pose/decision.json) — `results/nine_goal_2026_11_11/pose`
- [pose cgd transfer 2026 11 12](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/pose_cgd_transfer_2026_11_12/decision.json) — `results/nine_goal_2026_11_11/pose_cgd_transfer_2026_11_12`
- [released cnn 2026 11 12](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/released_cnn_2026_11_12/decision.json) — `results/nine_goal_2026_11_11/released_cnn_2026_11_12`
- [spatial](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/spatial/decision.json) — `results/nine_goal_2026_11_11/spatial`
- [specialists 2026 11 12](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/specialists_2026_11_12/decision.json) — `results/nine_goal_2026_11_11/specialists_2026_11_12`
- [specialists board 2026 11 12](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/specialists_board_2026_11_12/decision.json) — `results/nine_goal_2026_11_11/specialists_board_2026_11_12`
- [specialists native 2026 11 12](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/specialists_native_2026_11_12/decision.json) — `results/nine_goal_2026_11_11/specialists_native_2026_11_12`
- [specialists neck 2026 11 12](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/specialists_neck_2026_11_12/decision.json) — `results/nine_goal_2026_11_11/specialists_neck_2026_11_12`
- [Strongest image-model failure repair — November 12, 2026](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/strong_image_repair_2026_11_12/README.md) — `results/nine_goal_2026_11_11/strong_image_repair_2026_11_12`
- [visual adapter](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/nine_goal_2026_11_11/strong_image_repair_2026_11_12/visual_adapter/comparison.json) — `results/nine_goal_2026_11_11/strong_image_repair_2026_11_12/visual_adapter`
- [Fretboard alignment experiment and next steps](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/online_pilot_v3/README.md) — `results/online_pilot_v3`
- [Invalid data-preparation attempt](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/online_pilot_v4/README.md) — `results/online_pilot_v4`
- [Continued model experiments and decisions](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/online_pilot_v6/README.md) — `results/online_pilot_v6`
- [Third instructor, fixed model: the added data hurts overall](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/online_pilot_v7/README.md) — `results/online_pilot_v7`
- [Frozen assignment checkpoint versus MediaPipe](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/pose_checkpoint_diagnostic/README.md) — `results/pose_checkpoint_diagnostic`
- [Frozen MobileNet visual feature diagnostic](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/pretrained_visual_diagnostic/README.md) — `results/pretrained_visual_diagnostic`
- [Public-data route for the next geometry experiment](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/public_geometry_sources_2026_11_09/README.md) — `results/public_geometry_sources_2026_11_09`
- [Supervised C/G/D pilot: bounded cycle complete, performance target unmet](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/supervised_chords_v1/README.md) — `results/supervised_chords_v1`
- [crop fit](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/supervised_chords_v1/crop_fit/selection.json) — `results/supervised_chords_v1/crop_fit`
- [initial fit](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/supervised_chords_v1/initial_fit/selection.json) — `results/supervised_chords_v1/initial_fit`
- [TA edge/line experiment and nine-chord follow-up — November 11, 2026](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/ta_edges_2026_11_11/README.md) — `results/ta_edges_2026_11_11`
- [eight](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/ta_edges_2026_11_11/eight/results.json) — `results/ta_edges_2026_11_11/eight`
- [eight softmax](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/ta_edges_2026_11_11/eight_softmax/results.json) — `results/ta_edges_2026_11_11/eight_softmax`
- [nine](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/ta_edges_2026_11_11/nine/results.json) — `results/ta_edges_2026_11_11/nine`
- [nine f route](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/ta_edges_2026_11_11/nine_f_route/results.json) — `results/ta_edges_2026_11_11/nine_f_route`
- [nine finetune](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/ta_edges_2026_11_11/nine_finetune/history.json) — `results/ta_edges_2026_11_11/nine_finetune`
- [TA-guided model update — November 8, 2026](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/ta_feedback_2026_11_08/README.md) — `results/ta_feedback_2026_11_08`
- [chord fit](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/ta_feedback_2026_11_08/chord_fit/selection.json) — `results/ta_feedback_2026_11_08/chord_fit`
- [pose fit](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/ta_feedback_2026_11_08/pose_fit/history.json) — `results/ta_feedback_2026_11_08/pose_fit`
- [C audit and pretrained transformer — November 8, 2026](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/transformer_c_2026_11_08/README.md) — `results/transformer_c_2026_11_08`
- [fit](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/transformer_c_2026_11_08/fit/selection.json) — `results/transformer_c_2026_11_08/fit`
- [Production hosting and report verification](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/vercel_site_2026_11_09/README.md) — `results/vercel_site_2026_11_09`
