# Finger and Fretboard Model Plan

Proposed direction, November 8, 2026. Initial scope: visible open C/G/D fingerings, standard tuning, no capo, no barre chords, a fixed camera with the nut and first five frets available for calibration. The new output is **which finger contacts which string in which fret interval**. A separate decoder turns that structure into a chord estimate. Images supply localization evidence; room appearance and whole-image embeddings do not enter the chord decoder.

**Data sourcing constraint, November 9:** the user will not supply additional recordings or annotations. Obtain suitable public research datasets or public-asset synthetic data. The [verified public-data route](results/public_geometry_sources_2026_11_09/README.md) includes 900 locally available GuiFiR training clips and 29,051 sparse string/fret annotations, plus public joint/visibility datasets and a pretrained Hand5 estimator. Handle missing targets with partial supervision. Collection scenarios below describe desired coverage; they are not requests for the user to produce data.

**Latest completed experiment:** the [GuiFiR + pretrained-joint comparison](results/guifir_grid_geometry_2026_11_09/README.md) uses 10,064 no-capo native frames and frozen public 21-joint estimates to train string/fret relationship models. A refined raw geometry head improves tutorial C1/10→5/10 but reduces Will G11/13→3/13. Its safeguarded combination preserves G/D and improves Will C0/13→1/13; tutorial C stays1/10. The joint/board-only ablation gives the same safeguarded result, so learned weak fret probabilities have not demonstrated extra benefit. Full processing is73 ms median/80 ms p95 without capture/setup/smoothing; this is not a live response measurement. No model is promoted. The next public-data task is to verify source string order, absolute nut/fret numbering and contact-to-cell accuracy, then add suitable guitar-specific synthetic supervision. A larger image encoder does not resolve those missing physical targets.

**Progress update:** the [geometry feasibility test and public-marker prototypes have now been run](results/finger_fret_progress_2026_11_08/README.md). On 593 public annotated photos, assignment-derived and pretrained-encoder U-Nets were trained to localize four finger markers and board references. This is not yet the proposed 21-joint/contact model. Board tracking works on 7/8 closeup transfers, but exact contact mapping remains unverified. External tutorial C improves 1/10→5/10 while G/D regress; Will C stays 0/13. No model is promoted. The design below records the intended complete system and its unmet gates.

**November 9 follow-up:** the [paired joint/contact transfer experiment](results/joint_contact_expanded_2026_11_09/README.md) now trains all 21 joints plus five binary contact outputs using Contact4D and guitar press supervision. It uses 4,620 training crops with capture-separated monitoring, not thousands of independently labeled guitar images. Matched component estimates improve, but contact F1 remains below a trivial always-contact baseline. A fixed-field fallback reaches C 4/10 on tutorial holds and 7/13 on Will frames while losing G/D successes; no safe validation C correction passes, so both corrections are disabled. This does not complete the proposed guitar-specific finger-pad/contact-to-string model, physical visibility validation, or live trial. No model is promoted and reserves remain unused.

## Why we are changing direction

| Evidence from our experiments | Consequence for this plan |
|---|---|
| Early appearance/edge diagnostics clustered examples by source and neighboring frames; adding another instructor could improve one chord and destroy another. | Represent physical relationships and split by person/original recording. More adjacent frames are not independent evidence. |
| The current RGB model gets 20/30 tutorial holds, with C1/10, G9/10, D10/10; Will C remains 0/13. | Keep it as the reference. Report all classes and unknowns; improving C cannot silently sacrifice G/D. |
| The frozen DINOv2 experiment gets 14/30 holds, with C1/10, G6/10, D7/10. Its fixed blend also fails. | Stop choosing larger whole-image encoders as the next intervention. This experiment does not rule out every future transformer. |
| The assignment checkpoint gets 4/62 visible fingertip hits; the new generic-hand U-Net gets 2/62. These references are provisional AI labels. | Reuse the architecture and tools, but validate and adapt them on guitar-specific labels. Neither frozen checkpoint provides trusted contacts. |
| Our previous semantic model used relative hand joints plus a dominant line direction. It did not identify six strings, numbered frets, or contact points. | Build an actual calibrated fretboard grid and evaluate discrete string/fret assignments. |
| The C audit found overlapping fingers and substantially different views; no general empty-crop failure. | Establish a view where the necessary contacts are observable. Hidden evidence must produce uncertainty rather than invented coordinates. |

The [earlier audit](MODEL_AUDIT.md), [supervised pilot](results/supervised_chords_v1/README.md), [HF experiment](results/hf_chords_2026_11_08/README.md), [TA-guided comparison](results/ta_feedback_2026_11_08/README.md), [assignment-pose diagnostic](results/pose_checkpoint_diagnostic/README.md), and [C audit/transformer experiment](results/transformer_c_2026_11_08/README.md) remain the evidence record. Old measurements are not results for this proposed pipeline.

## The proposed pipeline

**Video → hand joints and finger contacts + calibrated fretboard grid → finger/string/fret probabilities → chord rules → stable estimate or unknown.**

| Component | Implementation | Output we can inspect |
|---|---|---|
| Recording and calibration | Frame the fretting hand and neck. On a hand-free keyframe, identify the nut, numbered fret wires and six string centerlines. Keep a separate detailed hand crop and a wider board field. | Setup quality, physical string order, fret numbers and a calibration overlay. |
| Guitar hand model | Adapt the assignment's ShallowUNet to predict all 21 wrist/knuckle/finger-joint heatmaps, four contact heatmaps for index/middle/ring/little fingers, and visibility/contact-state outputs. | Anatomical skeleton, visible contact estimates and uncertainty. |
| Fretboard geometry | Start with the marked grid. Add robust fitting of long string/fret segments and track the board between frames. Use a calibrated board coordinate system where appropriate. | Ordered strings/frets, reprojection error and tracking validity. |
| Contact assignment | Map estimated contact locations back from the hand crop into source pixels, then into the board grid. Measure distance using local string gaps and fret intervals. | For each finger: candidate string, fret, contact probability and unknown state. |
| Chord decoder | Match supported visible contact patterns to C/G/D templates, including declared G variants. Initially use rules; consider a small classifier on geometry only if rules cannot handle verified variation. | Chord candidate, supporting contacts, or unknown. |
| Temporal output | Require brief consistent contact evidence; clear stale positions when the hand/board is lost. Process the latest available frame. | Timestamped estimates and overlays showing the evidence used. |

Knuckles help identify a finger and constrain its chain, but **a knuckle is not the contact point**. Use MCP/PIP/DIP/tip relationships and explicitly supervised finger-pad contact locations. The first contact model excludes thumb fretting and barre techniques; the thumb remains part of the 21-joint hand pose.

## Fretboard geometry and contact semantics

Calibrate actual string centers, not just the wooden neck edges. Label physical strings explicitly as low E, A, D, G, B and high e; record camera mirroring and handedness. The nut or another numbered reference is necessary for absolute fret numbering. Track measured fret boundaries: frets are not uniformly spaced, and string spacing/taper should not be replaced with an assumed rectangular lattice.

Fit long grayscale line segments with ordering and robust outlier rejection. Gradients may help locate wires; they are not a chord-classification edge descriptor. Our existing dominant-axis fitter is insufficient because it does not distinguish frets from strings or establish their identities. Initial manual calibration avoids making automatic fret detection a dependency for the first feasibility test.

A homography can relate points on an approximately planar fretboard surface. It does **not** remove the depth/parallax error of a knuckle or lifted fingertip above that surface. Rectify the board using calibrated correspondences and verify its reprojection; use visible contact estimates for the string/fret mapping. Strong lens distortion, extreme views, heavy finger overlap or lost calibration require recalibration, another view or an unknown result. [OpenCV homography reference](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html).

The semantic record should distinguish:

- A visible estimated contact: finger ID, source-image contact coordinate, physical string ID, fret interval and uncertainty.
- A visibly non-contacting finger, an unobservable contact and a missing hand/board. Missing observations are not zeros at the nut or open-string labels.
- Visibly unfretted strings versus actually sounding open strings. Video of the fretting hand does not establish strumming, muting, pressure or the exact audible voicing.

For standard open C, the expected positive contacts include **A-string fret 3, D-string fret 2 and B-string fret 1**. The decoder matches string/fret structure rather than requiring one particular person's finger sizes or a fixed finger-ID convention. Unseen required contacts remain unknown; a projected point near a string alone does not prove a press. Outputs remain visible-fingering/chord estimates and reference tabs, not recovered sounding notes.

## Reusing the assignment code

Read-only review confirmed that the old notebook defines `ConvBlock` and `ShallowUNet`, with 21 output heatmaps. The accompanying helpers provide crop/affine transforms, Gaussian targets, a validity-weighted heatmap loss and `get_max_preds` decoding. Copy/adapt the needed definitions into the guitar project with attribution and original-file hashes; leave the assignment notebook, helpers, environment and checkpoint unchanged. Do not execute the notebook's training or inference cells as a project entry point.

| Reuse | Guitar-specific adaptation |
|---|---|
| Encoder/decoder and 21-joint ordering | Keep the joint head and add four finger-pad contact maps plus predicted visibility/contact-state heads. |
| Gaussian targets and affine geometry | Transform every joint, contact and board annotation consistently; retain inverse transforms to full-frame coordinates. |
| Heatmap loss | Mask unobservable targets and normalize point losses by valid targets. Supervise visible contact/non-contact states separately. |
| Heatmap decoding | Add validation-calibrated visibility and uncertainty handling. The notebook's visualization uses ground-truth visibility masks; live inference cannot use those masks. An argmax always returning a coordinate is not a valid detection. |
| Existing checkpoint | Test it as an initialization, then fine-tune on guitar labels. Compare the same architecture from random initialization to establish whether those weights help. |

Start with a detailed native-resolution hand field and a 224px model input; test a higher-resolution native input if local string separation/point errors demand it. Upsampling the old 112px inputs cannot restore missing detail. The architecture is convolutional, but coordinate scaling, heatmap sizes and output precision must be tested explicitly. Use masked joint/contact losses plus a visibility/contact-state loss; preserve a separate contact label for unobservable cases. Generic MediaPipe outputs may draft annotations, never serve as unreviewed guitar-contact ground truth.

## Data and annotation plan

**First, use a design-only feasibility set of 30 reformed holds: 10 per chord from at least three players.** Select existing exposed footage where the board can be calibrated; include difficult/occluded views and record their visibility. Mark the six strings, fret boundaries, identifiable joints, visible finger-pad contacts and uncertain cases. These examples are for design and must not later become a blind test. If the necessary contacts cannot be observed, establish a clearer camera condition before training.

**Then collect a small supervised pilot with eight players:** five reformed holds per chord/player gives 120 target holds and, at two annotated frames/hold, 240 target images. Use four players for training, two for validation and two held out for evaluation: 60/30/30 holds respectively. This is a pilot, not enough people for a broad population claim. Record all C/G/D in each person's camera/session and include releases; vary practical camera angles across holds/sessions. Add at least five non-target segments per player covering hand removal, transitions and unsupported shapes.

The two frames of a hold, simultaneous views of that hold, all recordings from a player and all augmented versions stay in the same partition. Count players, sessions, reformed holds, original frames and augmented views separately. Define splits before model tuning. A held-out session may receive the declared neutral-frame board calibration, but no held-out chord or hand-contact labels may update the model.

Each annotation stores source/frame hashes, player/session/hold IDs, intended chord/variant, tuning/capo/mirroring metadata, calibration references, visible joint coordinates, contact coordinates and string/fret IDs, and visibility/uncertainty masks. A guitarist should verify intended fingerings and visible contacts; double-review a subset and resolve disagreements rather than guessing hidden positions. During contact annotation, hide model predictions and intended chord labels where practical. Mark contacts from visible evidence, then compare with the separately recorded chord label; never fill in hidden contacts from a C/G/D template. Board calibration uses a neutral keyframe and is tracked; it is not a ground-truth grid supplied independently on every test frame.

HF/Keck class-folder images lack the new joint/contact/grid labels. Existing generic-hand data is useful for initialization, not proof of guitar geometry. GuiFiR motivates joint hand/fretboard estimation, but its released train split lacks dense pose GT and has unresolved weak-label semantics in our audit; official validation/test remain reserved. Do not treat its sparse tabs as verified dense contact labels or assume the described synthetic set is locally available. [Official GuiFiR release](https://github.com/kmu-ee-ailab/guifir_dataset).

The TA's approximately 4,000-image suggestion becomes a later target for diverse **guitar-specific original frames with useful geometry labels**, if the pilot learning curve warrants expansion. It is not met by 4,000 generic hand images or augmented copies, and it is not a prerequisite for testing the geometry.

## Augmentation and training

Use moderate rotation, translation, scale and lighting variation on training inputs, with every associated coordinate/mask transformed together. Keep the relevant hand/contact field in view; our previous clipped-thumb problem is a regression case. Initially avoid horizontal flips; enable them only with tested handedness/mirroring/string-identity handling. Synthetic occluders must update visibility masks. Small projective warps are image perturbations, not substitutes for real 3D viewpoint and occlusion diversity.

Train the added contact/state heads, then fine-tune the assignment-derived encoder/decoder on guitar labels. Select initialization, resolution, stopping point and thresholds using training/validation people only. Freeze the experiment protocol, seeds and evaluation criteria before the held-out player test. Never feed RGB embeddings, room/background features, person identity or chord labels into the geometric chord decoder.

## Build order and decisions

| Milestone | Work | Evidence required before proceeding |
|---|---|---|
| 1. Manual geometry feasibility | Calibrate boards and annotate visible contacts for the 30 design holds. Implement the contact-to-chord rules and overlays. | With manual geometry, target at least 90% correct among fully scorable supported holds and at least 80% of all preselected stable holds sufficiently observable. Retain unknowns and per-class counts. If visibility or rules fail, fix the recording condition/representation before training. |
| 2. Learned hand/contact model | Train on the new guitar annotations; compare assignment initialization with the same architecture initialized randomly. Keep board calibration manual. | Report miss-inclusive joint/contact errors, correct string+fret assignment, uncertainty and per-class chord results. Use label precision relative to local string gaps, not the old loose hand-box fingertip tolerance. |
| 3. Fitted board and tracking | Fit/track strings and numbered fret lines from the initial calibration. Replace manual per-frame board geometry. | Measure grid error, string/fret identity correctness and tracking failure. Preserve an explicit recalibration/unknown state. |
| 4. Integrated video recognition | Combine predicted contacts, tracked grid, rule decoder and short temporal consistency. Compare with the unchanged RGB reference on identical videos. | C must improve while G/D retain successes on comparable in-scope data. Report all examples, including unknowns and unsupported views; do not post-filter difficult cases. |
| 5. Real-time demonstration | Process latest frames at a rate such as 5Hz if measured compute allows; emit changes after brief consistent evidence, with a one-second heartbeat. | Measure capture-to-decision and actual chord-change response, targeting p95 below one second. Include detection, geometry, smoothing and buffering; report startup/calibration separately. |

These numerical thresholds are proposed engineering targets, not TA/course requirements or achieved results. The first step is milestone 1, not another end-to-end image-classifier training run.

## Evaluation that identifies the failing component

Run four controlled combinations: manual contacts/manual board; predicted contacts/manual board; manual contacts/tracked board; predicted contacts/tracked board. The manual combinations are diagnostic upper bounds, not deployable recognition scores. Keep their denominator/visibility conditions explicit. This separates observability/decoder problems from hand localization and board estimation failures.

Report joint localization, visible-contact detection precision/recall, exact string+fret assignment, board reprojection/tracking error, end-to-end hold accuracy/macro F1, C/G/D recall and precision, per-player results, coverage/unknowns, false positives on non-target segments and continuous-video transition delay. Missing model detections count as errors; unobservable point annotations are excluded from point-localization GT but remain in end-to-end coverage/unknown counts.

Proposed integrated targets are at least 80% recall for every supported class on held-out people, no G/D decline against the reference on the same comparable videos, and p95 capture-to-decision below one second. Report accepted-only accuracy only alongside all-hold recall and coverage. A contact error approaching half a local string gap can select the wrong string even if it passes the previous 10%-of-hand-box pose criterion. Explicitly test adjacent-string/fret boundaries, crop-to-frame round trips, string order, mirroring, drift, missing contacts and stale tracks.

Old Jo/Megan/Will/HF sets remain exposed regression diagnostics. MB and GuiFiR reserved evaluations stay untouched until a separate frozen evaluation decision. Keep the current model available while the geometry mode is developed; do not fall back to its image predictions inside a geometry evaluation and conceal missing contacts. Any changed recording condition is part of the product scope and must be declared when comparing scores.

## Deliverables and boundaries

Create a project-local hand/contact module, a fretboard geometry module and an integrated decoder/evaluator; reuse the existing video, timestamp, output, transform and latest-frame utilities. Save a new annotation protocol, module-level overlays, predicted contact records, independent metric recalculation and runtime logs. Preserve the old models and reports. The original planning change did not implement or train this system. Subsequent authorized component experiments are linked above; live capture, verified contact training and deployment remain uncompleted.

The working demonstration should visibly show the skeleton, calibrated strings/frets, inferred contacts and why the chord is accepted or unknown. Geometry rules are the first semantic baseline. A learned classifier over that structure, automatic board landmarks or a temporal transformer are later experiments only when a measured failure justifies them.
