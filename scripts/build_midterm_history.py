"""Preserve the historical experiment evidence as separate report/tab sources."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'report/midterm_history'
REV = 'e6596acbcbd8791dd0f1cc31e5ef15bf91e666de'
URL = f'https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/{REV}/'
records = []


def add(title, purpose, change, decision, reports=(), metrics=(), note=''):
    records.append(dict(title=title, purpose=purpose, change=change, decision=decision,
                        reports=list(reports), metrics=list(metrics), note=note))


def metric_rows(obj, prefix=''):
    rows = []
    if isinstance(obj, dict):
        if 'confusion_matrix' in obj and ('accuracy' in obj or 'target_correct' in obj):
            matrix = obj['confusion_matrix']; total = sum(sum(r) for r in matrix)
            correct = sum(row[i] for i, row in enumerate(matrix) if i < len(row))
            names = obj.get('labels', [])
            per = obj.get('per_class', {})
            parts = [f"{c}:{per[c]['correct']}/{per[c]['total']}" for c in ('C', 'G', 'D') if c in per]
            if not parts and names:
                parts = [f'{c}:{matrix[names.index(c)][names.index(c)]}/{sum(matrix[names.index(c)])}' for c in ('C','G','D') if c in names]
            rows.append([prefix or 'Result', str(correct), str(total), f'{correct/max(total,1):.1%}',
                         f"{obj.get('macro_f1', obj.get('target_macro_f1', 0)):.3f}", '; '.join(parts)])
            return rows
        for k,v in obj.items():
            if k not in ('protocol', 'source_sha256', 'source_families', 'instructor_id', 'source_id', 'class_weights', 'state_dict',
                         'candidates', 'selection', 'rows', 'manifest', 'confusions', 'data', 'inputs', 'history'):
                rows += metric_rows(v, f'{prefix} / {k}'.strip(' /'))
    elif isinstance(obj, list) and len(obj) <= 24:
        for i,v in enumerate(obj): rows += metric_rows(v, f'{prefix} [{i}]')
    return rows


def point_rows(obj, prefix=''):
    if isinstance(obj, dict):
        if all(k in obj for k in ('tp','fp','fn','precision','recall','f1')):
            return [[prefix, *[str(obj[k]) for k in ('tp','fp','fn')], *[f'{obj[k]:.3f}' for k in ('precision','recall','f1')]]]
        return [r for k,v in obj.items() if k not in ('data','history','selection','chord_selection','pose_candidates') for r in point_rows(v,f'{prefix} / {k}'.strip(' /'))]
    return []


add('01 · Original landmark baseline', 'Test five-chord image recognition with anatomical landmarks.',
    'MediaPipe landmarks, normalized hand geometry and 3-nearest-neighbor classification; compare the fixed Canny feature addition.',
    '5/63 supplied test images correct for both recorded configurations. Landmark non-detections dominate; reject as a useful video recognizer.',
    metrics=['results/metrics.json'], note='This precedes the October 11 proposal. Supplied image splits were exploratory and not person/take-disjoint. Do not call this 5/63 a blind video score.')
add('02 · Appearance fallback', 'Determine whether direct crop appearance works when joints are missing.',
    'Use normalized coarse intensities plus Canny density and the existing 3-NN; select edge weight on100 validation images.',
    'Supplied image test improves from46/63 intensity-only to48/63 with edges. This motivates a working prototype but does not establish new-player transfer.',
    metrics=['results/appearance_metrics.json'], note='300 train/100 validation/63 supplied test images; the supplied test had already been inspected. No explicit finger/string geometry is recovered.')
add('03 · Matched-recording prototype', 'Demonstrate the full video-to-chord/reference-tab path.',
    'Adapt appearance3-NN using first strums from five Will recordings; select on second strums and evaluate third strums.',
    'Adapted intensity and edge models get48/48 sampled holdout frames, but background alone also gets48/48. This validates matched-recording operation and exposes scene confounding.',
    metrics=['results/recorded/metrics.json','results/recorded_demo/evaluation.json'], note='51 training/54 validation/48 sampled holdout frames; five original recordings, zero independent test recordings. The continuous decoded demo has its own frame denominator. Reference fingerings are stored examples, not recovered notes.')
for version, title, change, decision in [
    (1,'First online transfer','36 Andy tutorial training frames versus40 Will development frames; broad/tight/edge/background controls.','Broad13/40, tight10/40, tight+edges9/40; no useful transfer.'),
    (2,'Crop repair','Repair a G hand crop that clipped part of the hand, keeping the same sources and labels.','Tight+edges rises9/40→12/40; broad stays13/40. Crop repair is real but recognition is still poor.'),
    (3,'Assisted perspective alignment','Four estimated nut-to-third-fret anchors and a256×192 canonical warp; same3-NN.','Aligned grayscale2/40 and aligned edges1/40 versus10/40 and12/40 before alignment. Reject this complete normalization procedure.'),
    (4,'Invalid Phil data attempt','An attempted second-instructor dataset includes a disputed Phil C interval.','INVALID: transition/conflicting evidence invalidates the entire run. Retain it as a data-quality failure; do not count its score as model evidence.'),
    (5,'Balanced second instructor','Add Tony G/C/D intervals, keeping training balanced at72 frames and the same40-frame development set.','Edges17/40, macro F1.315: C3/13,G0/13,D14/14. Improvement comes entirely from D; retain only as the historical appearance reference.'),
    (6,'HOG with nearest neighbors','Replace intensity/edge descriptor with fixed1764-dimensional HOG, keeping3-NN and72/40 split.','HOG3-NN3/40, F1.050, below edge reference17/40. Reject.'),
]:
    directory=f'results/online_pilot_v{version}'
    docs=[directory+'/README.md'] if (ROOT/directory/'README.md').exists() else []
    add(f'{version+3:02d} · {title}', 'Improve transfer while preserving matched controls.', change, decision,
        reports=docs, metrics=[] if docs and version!=5 else ([directory+'/metrics.json'] if version!=4 else []),
        note='All40 Will frames are exposed development data from three original recordings, not40 independent held shapes. The invalid V4 is excluded from performance comparisons.' if version==4 else 'Historical Canny/HOG trials preceded the TA recommendation to emphasize complete hands and relationships. Their failures are retained, not overwritten.')
add('10 · HOG linear SVM', 'Isolate classifier choice on the same HOG features.',
    'Fixed linear SVM C=1 on the V6 HOG rows; no search.', '14/40, F1.183; ties the constant-D accuracy and fails the three-class objective.',
    reports=['results/online_pilot_v6/README.md'], metrics=['results/linear_hog_diagnostic/metrics.json'])
add('11 · Landmark context test', 'Check whether more palm/wrist context rescues detection.',
    'Full frame or padded broad crop, with ROI-based hand selection.', 'Training detections improve, but development coverage falls to3/40 or0/40 and neither classifier gets a correct frame.',
    reports=['results/landmark_context_diagnostic/README.md'], metrics=['results/landmark_video_diagnostic/metrics.json'])
add('12 · Frozen visual encoder', 'Test pretrained image features before costly fine-tuning.',
    'Frozen ImageNet MobileNetV2 pooled1280D features with3-NN and fixed linear SVM; include background controls.',
    'Hand3-NN12/40; hand SVM6/40. Background3-NN21/40 is higher, so it cannot be reported as chord recognition.', reports=['results/pretrained_visual_diagnostic/README.md'])
add('13 · Third instructor V7', 'Test whether an additional instructor improves the retained appearance model.',
    'Add Justin; balanced108 training frames; preserve all old V5 features and labels.',
    '17/40→10/40. Seven C errors improve but all14 previously correct D frames become errors. Reject V7; preserve V5.', reports=['results/online_pilot_v7/README.md'])
add('14 · Representation and code audit', 'Explain why adding data can make recognition worse.',
    'Held-source/held-instructor neighbor audits, distance decomposition, fixed context intervention, and four bounded implementation repairs.',
    'Source-excluded7/108 and instructor-excluded31/108 despite frame-excluded108/108. Source clustering is supported; background alone is not isolated as the sole cause. Repairs reproduce old scores exactly.',
    reports=['MODEL_AUDIT.md','results/model_audit_diagnostics/README.md'])
add('15 · Audio and tuning diagnostics', 'Keep separate acoustic evidence and tuning functionality documented.',
    'Untrained36-template chroma matcher plus single-string pYIN cents diagnostic; no visual/audio fusion.',
    'Audio corroborates20/40 development timestamps and abstains on20; it is not visual accuracy or contact ground truth.',
    reports=['results/audio_reference_diagnostic/README.md'], metrics=['results/audio_crosscheck.json','results/isolated_reference_tuning.json'],
    note='Audio uses one-second windows with lookahead. Tuning estimates individual stable notes, not strummed-chord tuning or exact visual fingering.')
add('16 · Frozen assignment joints', 'Test whether the old assignment checkpoint provides better guitar fingertips.',
    'Frozen assignment U-Net versus MediaPipe on the same24 existing frames and62 provisional visible fingertip references.',
    'Assignment4/62 hits, MediaPipe448px21/62 and same112px22/62. Always returning coordinates is not reliable localization.', reports=['results/pose_checkpoint_diagnostic/README.md'])
add('17 · Supervised initial ladder', 'Replace similarity matching with a source-separated learned classifier.',
    '51 reformed training holds/102 frames, four instructors; whole-instructor CV selects frozen/fine-tuned MobileNetV2, compared with appearance, context and constants.',
    'Fine-tuned17/30 external-development holds, F1.452,C0/10; frozen19/30,F1.556. The selected candidate fails the predeclared gates.',
    reports=['results/supervised_chords_v1/INITIAL_RESULT.md','results/supervised_chords_v1/PLAN.md'],metrics=['results/supervised_chords_v1/initial_external/metrics.json'])
add('18 · Supervised framing correction', 'Repair clipped anatomy and context contamination without changing labels.',
    'Freeze seven shared hand-field repairs and six context changes before refitting the same ladder.',
    'Fine-tuned17/30,F1.450,C0/10 remains unchanged in accuracy. Improved internal CV does not transfer; stop the bounded ladder.',
    reports=['results/supervised_chords_v1/README.md','results/supervised_chords_v1/LEDGER.md','results/supervised_chords_v1/CROP_CHANGES.md'])
add('19 · HF frozen-feature model', 'Use all cleaned public C/G/D image examples instead of a small subset.',
    '193 cleaned training images,87 validation,43 supplied test; freeze MobileNetV2 and train the chord head.',
    '28/43 supplied test; tutorial17/30 with C10/G0/D7; Will17/40 with C4/G0/D13. G collapse prevents promotion.', reports=['results/hf_chords_2026_11_08/README.md'])
add('20 · HF fine-tuned model', 'Adapt the pretrained image representation to chord photos.',
    'Fine-tune MobileNetV2 with cleaned class/capture-balanced training and the same supplied validation/test splits.',
    '31/43 supplied test but15/30 tutorial holds with C9/G0/D6 and14/40 Will frames, all correct D. Reject as a replacement.', reports=['results/hf_chords_2026_11_08/README.md'])
add('21 · TA-guided model comparison', 'Apply augmentation, more data, U-Net, finger relationships, line fitting and runtime guidance.',
    '1,058 originals from tutorials/HF/Keck, training augmentation; compare RGB, pretrained/generic pose relationships and a trained U-Net with consistent source weighting.',
    'Selected RGB: tutorial20/30 (C1/G9/D10), Will25/40 (C0/G11/D14), HF30/43. Generic pose remains poor; C unresolved.', reports=['results/ta_feedback_2026_11_08/README.md','results/ta_feedback_2026_11_08/PLAN.md'])
add('22 · C audit and DINOv2', 'Test whether a pretrained transformer solves C while preserving G/D.',
    'Review47 exposed C inputs plus27 training examples; frozen DINOv2 ViT-S/14 CLS/patch heads and fixed blend, selected by instructor CV.',
    'Pure transformer14/30 tutorial holds (C1/G6/D7) versus RGB20/30. Will C0/13; neither pure nor blend passes. Reject this frozen-feature configuration.', reports=['results/transformer_c_2026_11_08/README.md','results/transformer_c_2026_11_08/PLAN.md'])
add('23 · Geometry feasibility', 'Determine whether contacts and board relationships are observable before training.',
    '30 preselected design holds, provisional visible-point audit, conservative physical decoder and assisted closeup tracking.',
    'Reliable physical contacts are not established; view resolution and ambiguity must remain visible. The coordinate upper bound is not deployable accuracy.', reports=['results/finger_fret_progress_2026_11_08/README.md'],
    note='This is the overview for the seven following marker models. The full shared report contains their complete comparison. Their individual tabs preserve model-specific protocols and selected metrics.')
for num,folder,title,change,decision in [
    (24,'finger_fret_2026_11_08','Anonymous U-Net128 random','Train an assignment-architecture U-Net with random initialization on247 annotated originals, predicting anonymous finger, fret and string unions.','Validation finger F1.834; photo automatic target2/5 and strict finger hits21/63. Physical mapping not demonstrated.'),
    (25,'finger_fret_2026_11_08','Anonymous U-Net assignment','Same anonymous model initialized from the old assignment weights; retain all histories and decoder calibration.','Photo coarse F1.871 versus random.873; strict hits22/63 versus21/63. No established transfer improvement.'),
    (26,'finger_fret_refine_2026_11_08','Anonymous U-Net256','Increase native localization resolution; same247 originals and source partitions.','Validation F1.836; photo automatic4/5 and strict hits25/63. Small photo sample and poor footage transfer prevent a generalization claim.'),
    (27,'finger_fret_named_2026_11_08','Named fingers guitar init','Separate provisional index/middle/ring/little and six ordered string channels; initialize from guitar marker training.','Validation finger F1.608; strict photo hits19/63; G/D guard fails.'),
    (28,'finger_fret_named_assignment_2026_11_08','Named assignment filters','Transfer anatomical assignment tip filters8/12/16/20 and backbone into the named-marker model.','Validation finger F1.656; strict photo hits15/63; G/D guard fails.'),
    (29,'finger_fret_full_2026_11_08','Full public-photo U-Net','Expand to593 public annotated photos,510 training originals; balance source localization losses.','Validation finger F1.720; strict photo hits21/63; automatic target3/5; G/D guard fails.'),
    (30,'finger_fret_mobile_2026_11_08','MobileNet U-Net','Use a pretrained MobileNet spatial encoder with the same510 training originals and marker targets.','Validation finger F1.469; strict photo hits12/63; automatic target3/5. Larger pretrained encoder does not resolve localization.'),
    (31,'finger_fret_spatial_2026_11_08','Single-location refinement','Refine full-data U-Net using spatial cross-entropy for single-point channels, retaining fret-union supervision.','Selected epoch5/10; F1.709; tutorial C5/G6/D6, Will C0/G7/D1. Strongest rejected diagnostic, not a promoted model.'),
]:
    add(f'{num:02d} · {title}', 'Learn precise guitar marker relationships without an RGB chord embedding.',change,decision,
        reports=[f'results/{folder}/PROTOCOL.md'], metrics=[f'results/{folder}/selection.json',f'results/{folder}/test_results.json',f'results/{folder}/existing_results.json'],
        note='Shared context: tab23. Public photo test contains only five target images (C1/G2/D2) and20 other chords. Finger markers and their inferred identities are provisional source labels, not verified contact/visibility or21 joints. The25-assignment variant shares a directory with24; its initialization-specific metrics are identified in the archived protocol and shared report, not invented as a second selected checkpoint.')
add('32 · Initial joint-contact pilot', 'Train21 joints plus contact state using public interaction data.',
    '480 correlated Contact4D hand/view crops plus163 guitar press crops; assignment-derived U-Net with five binary contact logits,12 epochs.',
    'No safe validation C gain, correction disabled. Raw tutorial C0/G3/D2; no correct Will frames. Baseline fallback is not improvement.', reports=['results/joint_contact_2026_11_09/README.md','results/joint_contact_2026_11_09/PROTOCOL.md'])
add('33 · Expanded joint-contact data', 'Test whether more capture-separated public hand/contact data improves transfer.',
    'Expand to4,620 training crops; mask absent supervision; repair batch-loss normalization before the retained fit; compare matched checkpoints.',
    'Monitoring joint error16.44→13.80px improves, but contact F1 remains below always-contact. C/G/D preservation gates fail; rejected.', reports=['results/joint_contact_expanded_2026_11_09/README.md','results/joint_contact_expanded_2026_11_09/PROTOCOL.md'])
add('34 · Fixed-field fallback', 'Test whether assisted cropping hides useful finger geometry.',
    'Same expanded joint/contact model, separately fitted coordinate head using the full existing hand field when assistance fails.',
    'Raw tutorial C4/G5/D3; Will C7/13 but G0 and D0. Validation C gain loses four correct G/D examples, so correction is disabled.', reports=['results/joint_contact_field_2026_11_09/README.md','results/joint_contact_field_2026_11_09/PROTOCOL.md'])
add('35 · Public dataset access audit', 'Find data without asking the user for new recordings or labels.',
    'Audit official GuiFiR availability, weak-label schema, joint/contact sources, licensing and pretrained joint assets.',
    'Verify900 available train clips/29,051 sparse labels; dense train joint/contact GT is absent. Define the public pretrained-joint route without treating sparse tabs as verified contact coordinates.', reports=['results/public_geometry_sources_2026_11_09/README.md'])
add('36 · GuiFiR uniform relationships', 'Train finger-to-board weak relationships using public footage and pretrained joints.',
    '10,064 no-capo frames/389 clips;18,911 views;33 train/3 monitoring song families. Frozen RTMPose joints plus281 geometric features,281→128→120 string/fret MLP,30 epochs.',
    'Epoch10:48.3% known-string accuracy versus47.4% constant baseline. Combined tutorial C unchanged; no demonstrated benefit over joint/board-only ablation.', reports=['results/guifir_geometry_2026_11_09/README.md','results/guifir_geometry_2026_11_09/PROTOCOL.md'], metrics=['results/guifir_geometry_2026_11_09/reused_results.json'])
add('37 · GuiFiR actual intervals', 'Replace uniform fret-spacing assumptions with hand-conditioned estimated wire intervals.',
    'Replay identical images/joints/labels/masks; join fragments and fit grayscale ridges; interpolate actual estimated intervals with estimated nut-side direction.',
    'Weak-string accuracy47.2% below constant47.4%. Raw tutorial C5/G10/D10 but Will G3/13. Safeguarded Will C0→1/13 with G/D preserved; tutorial C unchanged. No promotion.', reports=['results/guifir_grid_geometry_2026_11_09/README.md','results/guifir_grid_geometry_2026_11_09/PROTOCOL.md','results/guifir_grid_geometry_2026_11_09/REPRODUCE.md'])

overview = '''# Guitar Chord Tab Creator — Midterm working report

Group26 · CIS5810 · Working draft, November9,2026

## Group information

| Member | Email | Planned work stream from proposal |
|---|---|---|
| Amiel Shah | amiels@wharton.upenn.edu | Data acquisition, labels and source review |
| Sachith Mankala | sachithm@engineering.upenn.edu | Features and model experiments |
| Will Sanz | willsanz@engineering.upenn.edu | Evaluation, runtime integration and reporting |

These are proposal responsibilities, not verified completed contributions. Will supplied the original labeled recordings. Codex generated and executed substantial code, experiments, source research and prose; the group must review the technical claims and disclose this assistance. Do not invent member contributions.

## Project summary, goals and audience

We are developing a tool for beginner guitarists that turns a performance video into a timestamped chord sequence, annotated video and stored reference fingerings. The initial demonstration covers G/C/D/Em/Am in standard tuning without a capo. The more demanding transfer experiments concentrate on C/G/D. We do not claim to recover exact sounded notes, arbitrary voicings, barre chords, all hidden finger contacts or general guitar tablature.

The proposed semantic direction is video → fretting-hand joints/contact evidence and a calibrated fretboard → finger/string/fret relationships → supported chord or unknown → temporally stable output. Localization still requires image pixels. The aim is to prevent room, clothing and guitar appearance from becoming the chord representation.

## Course report requirements and dates

The user-supplied staff reminder states that the midterm report is due November20 and must be a PDF containing group number/names/emails, title and summary, goals/audience, pipeline, baseline results, results from at least three development iterations building on the proposal, and timeline/milestones/member responsibilities. Its emphasis is pipeline design, baseline evidence and iteration results. Demo day is Sunday December6, approximately noon–5PM. This document is the detailed working record; it has not been submitted or represented as the final reviewed PDF.

The screenshot is a source of report requirements, not an instruction to post, contact staff or submit work. Earlier verified project guidance and links are preserved in COURSE_REQUIREMENTS.md. A failed but correctly evaluated experiment informs the design; an invalid-label run is retained but not counted as performance evidence. We should select three coherent development stories for the concise submission, with this full log as supporting evidence.

## Baseline and evolution

| Stage | Measured outcome | Interpretation |
|---|---|---|
| Original landmark image baseline |5/63 supplied image test | Detection/representation failure; exploratory split |
| Appearance image fallback |48/63 supplied image test | Better same-dataset score; no unseen-player guarantee |
| Matched-recording adaptation |48/48 sampled third-strum frames; background also48/48 | Working demo, strong confounding warning |
| Source-separated edge reference V5 |17/40 Will frames; C3/G0/D14 | Helps D only; three-class task unresolved |
| Supervised initial/crop-corrected fine-tune |17/30 tutorial holds, C0/10 in both | Internal validation gain does not transfer |
| HF fine-tuning |31/43 supplied images; tutorial C9/G0/D6 | C gain sacrifices G/D |
| TA-guided RGB reference |Tutorial C1/G9/D10; Will C0/G11/D14 | Best retained practical reference, C unresolved |
| Frozen DINOv2 |Tutorial C1/G6/D7 | Larger frozen image encoder fails |
| Marker geometry |Tutorial C5/G6/D6; Will C0/G7/D1 | Coordinates can encode shape, localization insufficient |
| Expanded joint/contact |Improved component error, failed contact baseline and chord guards | More generic interaction data is insufficient |
| GuiFiR refined relations |Raw tutorial C5/G10/D10; Will C6/G3/D14 | Some C signal, G tradeoff; protected path only adds one Will C |

The rows use different datasets and units. They are a chronological evidence map, not a single ranking. Compare variants only on identical frames/holds with their reported controls. All later tutorial/Will/HF comparisons are exposed development data, not repeated fresh tests.

## Current result and limits

The safeguarded GuiFiR combination preserves tutorial G9/10,D10/10,Will G11/13,D14/14 and HF G7/14,D11/15. It adds one Will C frame (0/13→1/13), but tutorial C remains1/10 and HF C remains12/14. It fails the full tutorial-C improvement gate. The same protected outcome is obtained from joints/board features alone; extra learned weak fret distributions have not demonstrated benefit. Current app behavior is retained.

Complete combined CPU processing is73ms median/80ms p95 on the measured machine, versus30ms median for RGB alone. Camera capture, initial field setup, physical calibration, smoothing and actual chord-change latency are excluded. Fast compute does not establish a live one-second response or accurate contact inference.

## Three development stories for the midterm

1. Source-separated appearance and representation controls: better same-recording scores failed to transfer; source/neighbor audits changed the data strategy.
2. Supervised and pretrained representation comparisons: source-grouped MobileNet, data/crop corrections and DINOv2 showed that a larger encoder or better internal score did not solve C without tradeoffs.
3. Structured geometry: public markers, joint/contact transfer and GuiFiR exposed the precision and label semantics required for finger-to-string/fret mapping. Keep positive component changes and negative chord results together.

Every numbered tab retains its hypothesis, changes, results, interpretation, failure status and links to original protocols/weights/predictions. Additional diagnostics are identified explicitly, rather than padding the assessed iteration count.

## Timeline and responsibilities

| Time | Deliverable | Proposed lead / status |
|---|---|---|
| Completed through Nov9 | Baselines, transfer studies, supervised/transformer/geometry/contact/GuiFiR evidence | Code and results preserved; human review of labels/claims outstanding |
| Nov9–13 | Complete history and test a nonlinear finger-relationship decoder; verify physical grid assumptions | Sachith model stream; Amiel data audit; Will integration/reporting (proposed) |
| Nov14–19 | Freeze report comparisons, review at least three iteration stories, document contributions and prepare PDF | All; Will report integration (proposed) |
| Nov20 | Reviewed midterm PDF and TA progress check | All; not submitted |
| Nov21–Dec5 | Further evaluated iterations selected from measured failures, supported-condition demonstration and latency/rejection checks | All; do not pre-count future experiments |
| Dec6 | Five-minute project demo/presentation; staff reminder gives approximate noon–5PM event window | All members; final logistics to verify |
| Dec10 | Final report/code/demo/supporting materials per earlier project handout | All; confirm later course announcements |

No new user recordings or annotations are assumed. Continue with public research data or permitted synthetic supervision. Public access does not imply redistribution rights; raw assets with restrictive or unclear terms remain local.

## Evaluation and preservation policy

Keep original sources read-only; each experiment receives a distinct result directory, pre-fit protocol, source/input/model hashes, split definitions, normalization/loss settings, all candidate histories, validation-only selection, weights, raw prediction records, aggregate metrics, missing/unknown counts, timing scope and decision. Never overwrite an older result. Preserve stopped/invalid runs with their reason and exclude them from success claims. Record whether an improvement survives the C/G/D guard and whether the new component beats its ablation and a simple baseline.

Current comparison units are30 two-frame tutorial holds,40 Will frames and43 HF images. Frames from the same hold/source remain correlated. Source-person overlap in public images is unresolved. Generic joints are not verified contact pads; sparse audio-derived tabs are not dense joint/contact GT. A first-visible fret reference is not an absolute numbered fret grid. These distinctions explain why more images alone need not solve the task.

## Source record and disclosure

Original proposal: report/group26_project_proposal.pdf and the corresponding .docx. Repository evidence is pinned to commit e6596ac for the historical import; newer experiments get new immutable records. Group details and proposed duties come from the original proposal. Staff reminder requirements come from the user attachment; earlier source links are retained in COURSE_REQUIREMENTS.md. Codex assistance must be reviewed and disclosed rather than described as verified human annotation or completed member work.
'''

research='''# TA advice, related work and the next controlled test

## Re-evaluating the TA recommendations

| Advice recalled from the meeting | What has been tried | Evidence-driven next action |
|---|---|---|
| Rotation/translation for camera angle | Consistent training augmentation in the TA/geometry/GuiFiR runs | Keep transforms consistent;2D warps do not create hidden contact evidence or3D viewpoints |
| More public data, roughly4,000 images | Public chord photos,593 annotated marker photos,4,620 joint/contact crops,10,064 GuiFiR no-capo frames | Count independent sources and target quality; correlated frames are not new players |
| U-Net | Generic and guitar marker/joint/contact U-Nets, multiple initializations and resolutions | Separate coarse finger hits from sub-string-gap localization and contact correctness |
| Transformer after enough data | Frozen DINOv2 heads and blend | Reject that configuration; larger models do not repair missing/incorrect physical supervision |
| Infer roughly once per second | Recorded one-Hz runners and compute benchmarks | Measure real capture-to-decision and transitions after accuracy works; do not claim a camera trial |
| Avoid fragmented edge descriptors; use line fitting | Short-segment aggregation, hand-conditioned lines and grayscale ridge profiles | Fit/validate a coherent grid, not arbitrary edge density or the first visible wire |
| Semantic finger relationships | Marker coordinates,21-joint/contact heads and GuiFiR relationship probabilities | Test nonlinear hand-shape relationships separately from unreliable absolute fret estimates |

## Primary-source research reviewed November9

GuiFiR’s official release describes joint hand/fretboard estimation with weak sparse tablature; the train split lacks dense hand-pose GT. The associated lab description also uses strongly annotated synthetic composites. Our frozen-joint MLP is a partial experiment, not their full training system. This motivates separating supervision quality from model size.
https://github.com/kmu-ee-ailab/guifir_dataset
https://ailab.kookmin.ac.kr/publications/2026-07-15-guifir-weakly-supervised-learning-of-han/

Albert Mitjans Coma’s original repository predicts separate finger/fret/string heatmaps and provides public marker data. Those annotated photos were already used in our marker experiments. Its reported component scores are the author’s results, not a reproduced end-to-end chord benchmark here. The original paper describes visible pressing-finger annotation, but our identity/visibility/contact semantics still require validation.
https://github.com/AlbertMitjans/chord-detection
https://diposit.ub.edu/bitstreams/2cf4fe21-4087-41ec-861e-9e63c84cc68c/download

Guitar-Analyzer is a public MIT-code MVP that uses four fretboard corners, a homography, estimated fret locations and fingertip mapping. It explicitly does not implement chord recognition. Its string routine divides the rectified board into equal stripes; its mapping selects nearby estimated references. These implementation choices are useful leads, not proof of physically calibrated contacts or a working solution for our recordings. No third-party model/checkpoint was executed for this review.
https://github.com/MaksymMaryniuk/Guitar-Analyzer

The2023 Applied Sciences study uses MediaPipe motion capture and a separate audio note detector for guitar performance assessment. Its tasks and recording conditions differ from open C/G/D recognition across our sources; published scores cannot be transferred to this project. It supports testing structured landmarks and nonlinear classifiers as a controlled hypothesis rather than using more whole-image embeddings.
https://www.mdpi.com/2076-3417/13/10/6302

The skeleton graph literature models joint dependencies explicitly. It is an architectural motivation, not a guitar benchmark or a claim that a graph network will solve occlusion. Our next small test can encode normalized pairwise joint distances and local bends without installing a large model or pretending to have dense guitar contact labels.
https://arxiv.org/abs/1801.07455

## Next predeclared experiment

After the historical document is complete, test a nonlinear, source-balanced classifier over normalized pairwise joint distances and finger bends. Keep the same pretrained joints and chord inputs. Exclude RGB embeddings and guessed absolute first-visible-fret indices from the primary features. Compare against a linear head on the same features and the existing joint/board head. Select using training-group validation and the existing photo validation, freeze before footage scoring, retain missing observations and all variants, and require a C gain while preserving G/D. This is hand-shape recognition from finger positions; it must not be called verified finger-pad-to-string mapping.

If this fails, prioritize public guitar-specific synthetic contact/grid supervision or a validated calibrated board representation before another model-size increase. Record the negative result and its causal limits. No new user data is required, no reserve is silently opened, and no successful result is assumed in advance.
'''


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    latest=OUT/'latest_progress.md'
    entries=[dict(title='00 · Midterm report draft',body=(latest.read_text()+'\n'if latest.exists()else'')+overview,sources=[])];all_sources={}
    for i,r in enumerate(records,1):
        body=f"# {r['title']}\n\n## Question and hypothesis\n\n{r['purpose']}\n\n## What changed\n\n{r['change']}\n\n## Outcome and decision\n\n{r['decision']}\n\n"
        body+='Historical snapshot: subsequent experiments are separate tabs. Proposed next steps in an older report describe the decision at that time, not completed work or requests for new user data.\n\n'
        if r['note']:body+='## Interpretation and comparison boundaries\n\n'+r['note']+'\n\n'
        sources=r['reports']+r['metrics']
        for source in r['reports']:
            p=ROOT/source;assert p.is_file(),source
            text=p.read_text();body+='## Preserved detailed report — '+source+'\n\n'+re.sub(r'^# ', '### ', text,flags=re.M)+'\n\n'
        for source in r['metrics']:
            p=ROOT/source;assert p.is_file(),source
            data=json.loads(p.read_text());rows=metric_rows(data)
            if i in (24,25):
                initialization='random_init' if i==24 else 'assignment_init'
                if source.endswith('/selection.json'):
                    data=next(c for c in data['pose_candidates'] if c['initialization']==initialization)
                elif source.endswith('/test_results.json'):
                    data={**data,'pose':data['pose'][initialization]}
                    if i==25:data.pop('chords',None)
                elif i==25 and source.endswith('/existing_results.json'):
                    body+='The downstream chord head was fitted/scored for the selected random-initialized checkpoint. Those shared chord scores are not attributed to the assignment-initialized checkpoint.\n\n'
                    continue
                rows=metric_rows(data)
            body+='## Recorded measurements — '+source+'\n\n'
            if rows:
                body+='| Condition | Correct | Total | Accuracy | Macro F1 | C/G/D counts |\n|---|---:|---:|---:|---:|---|\n'
                for row in rows:body+='| '+' | '.join(x.replace('|','/') for x in row)+' |\n'
                body+='\nTotals include unknowns/other classes where present. Target macro F1 covers C/G/D only when that is the saved metric. Assisted/annotated-reference conditions are not automatic performance.\n\n'
            else:body+='This artifact records component/procedure evidence rather than an independently scorable chord confusion matrix. Use the source link for the complete structured record; no missing accuracy is invented.\n\n'
            points=point_rows(data)
            if points:
                body+='| Component condition | TP | FP | FN | Precision | Recall | F1 |\n|---|---:|---:|---:|---:|---:|---:|\n'
                body+=''.join('| '+' | '.join(row)+' |\n' for row in points)+'\nPoint tolerances and visibility/identity semantics are defined in the original protocol. These are localization/contact component counts, not chord accuracy.\n\n'
            if isinstance(data,dict):
                meta={k:v for k,v in data.items() if isinstance(v,(int,float,str,bool)) or v is None}
                if meta:body+='Selected artifact metadata:\n'+''.join(f'- {k}: {v}\n' for k,v in meta.items())+'\n'
        body+='## Reproduction and complete evidence\n\n'
        for source in sources:
            p=ROOT/source;digest=hashlib.sha256(p.read_bytes()).hexdigest();all_sources[source]=digest
            body+=f'- [{source}]({URL+source}) — SHA256 {digest}\n'
        body+='\nRaw source media and restrictive annotations remain local. Follow the linked protocol/reproduction instructions and source licenses. Checkpoints, candidate histories, predictions and runtime records remain in the original result directory; no old artifact was overwritten.\n'
        entries.append(dict(title=r['title'],body=body,sources=sources,purpose=r['purpose'],decision=r['decision']))
    entries.append(dict(title='38 · TA advice and research',body=research,sources=[]))
    entries.append(dict(title='39 · Ongoing experiment ledger',body='# Ongoing experiment ledger\n\n## Required record for every new iteration\n\nPreserve the question/hypothesis, prior result motivating it, exact data/source/license and split identities, target semantics/masks, preprocessing/augmentation, architecture and initialization, loss/optimizer/seed/budgets, all candidates, validation selection, freeze before reused comparison, complete C/G/D and unknown denominators, component baselines/ablations, inference timing scope, every error/interruption, final accept/reject decision and immutable evidence links. Use a new result directory and a new numbered document tab. Never overwrite a previous checkpoint/result or conceal a failed/invalid attempt.\n\n## Current status\n\nHistorical tabs00–38 are generated from preserved repository evidence. The next iteration will be recorded separately after the history is verified in Google Docs. Its outcome is not yet known. No new user recordings or labels, automatic submissions, camera access or reserve evaluation is assumed.\n',sources=[]))
    assert len(entries)==40 and len({e['title'] for e in entries})==40
    entries.extend(json.loads(p.read_text()) for p in sorted(OUT.glob('[0-9][0-9].json')) if int(p.stem)>=40)
    for entry in entries[40:]:
        for source in entry['sources']:
            all_sources[source]=hashlib.sha256((ROOT/source).read_bytes()).hexdigest()
    for i,e in enumerate(entries):
        e['index']=i;e.setdefault('historical_commit',REV)
        (OUT/f'{i:02d}.json').write_text(json.dumps(e,ensure_ascii=False,indent=2)+'\n')
        (OUT/f'{i:02d}.md').write_text(e['body'].rstrip()+'\n')
    (OUT/'manifest.json').write_text(json.dumps({'historical_commit':REV,'entries':[{k:e[k] for k in ['index','title','sources']}for e in entries],'source_sha256':all_sources,'doc_id':'1ip5qwj2XIlcdsgVCFGWnRH73giovuEPSHfQSSwpKh1Q'},indent=2)+'\n')
    (OUT/'README.md').write_text('# Midterm experiment history\n\nDetailed chronological report sources for the existing native Google Doc. Each numbered Markdown/JSON pair corresponds to one tab; the manifest pins original evidence bytes. Machine predictions/checkpoints remain in their original result directories. Entries are historical snapshots, not new blind results or verified human contributions.\n\n'+''.join(f"- [{e['title']}]({e['index']:02d}.md)\n"for e in entries))
    print(json.dumps({'tabs':len(entries),'words':sum(len(e['body'].split())for e in entries),'pinned_sources':len(all_sources)}))


if __name__=='__main__':main()
