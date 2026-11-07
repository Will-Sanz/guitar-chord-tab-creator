# TA check-in: Guitar Chord Tab Creator

Group 26: Amiel Shah, Sachith Mankala, Will Sanz. Evidence reviewed November 7, 2026.

The supervised C/G/D pilot now uses **51 reformed training holds from four
instructors and 30 external-development holds from two other instructors**.
The initial frozen-backbone head gets 19/30 holds (macro F1 .556); final-block
fine-tuning gets 17/30 (.452), including **0/10 C**. The initial promotion gate
fails. The completed framing correction also gets **17/30, F1 .450, C 0/10**
and fails. The bounded pilot is complete, but the performance target remains unmet.
V5 remains the tutorial reference and the five-class default
remains unchanged. This is a working prototype with unresolved recognition quality.

Read the [complete supervised result](results/supervised_chords_v1/README.md),
[updated native TA deck](https://docs.google.com/presentation/d/1ytbJ5vNAJ8ksT4Nw1iVTQBi-fNrgWbCwiEgx6BhDUFA/edit),
[deck PDF snapshot](results/supervised_chords_v1/ta_deck.pdf),
[supervised protocol](results/supervised_chords_v1/PLAN.md),
[initial result](results/supervised_chords_v1/INITIAL_RESULT.md), and
[reproduction guide](results/supervised_chords_v1/REPRODUCE.md). The older PDF and
review ZIP are historical snapshots; this brief and the native deck supersede them.
No TA contact, course submission or sharing change has been made automatically.

## Explain the work in two minutes

1. Near-perfect results on different strums of the same recordings were misleading:
   a background control also scored perfectly. We reset around source/instructor
   transfer and narrowed the visual vocabulary to C/G/D, with reference fingerings.
2. The earlier tutorial edge model improved from 12/40 to 17/40 Will frames after
   adding an instructor, but never recognized G. A third instructor regressed to
   10/40. Neighboring frames were not independent chord examples.
3. We acquired six original lessons with releases and reformed holds. Four entire
   instructors train; two others provide development evaluation. Two frames per
   hold are aggregated into one prediction. We do not call 162 frames 162 trials.
4. We compared matched appearance, frozen MobileNetV2 and final-block fine-tuning,
   with equally capable context models and all three constant controls. Epochs
   are selected only by leaving whole training instructors out, then refitting.
5. Initial fine-tuning improves internal macro F1 from .526 to .690, but external
   F1 falls from .556 frozen to .452 fine-tuned. C fails completely. We retain this
   negative evidence and apply the gates fixed before seeing external scores.
6. Error review found crop visibility defects missed by the first AI review.
   A bounded framing correction repairs feasible hand fields and a Dave context
   field containing a thumb fragment. Its result is exposed development, not a
   fresh test. No corrective result can replace V5 under the frozen policy.
7. The video path exports annotated footage, predictions, a timeline and reference
   fingerings. Its mistakes remain visible. Human label/voicing review and a
   reliable model on independent people remain necessary.

## Data and interpretation

| Split | Instructors | Reformed holds | Sampled frames |
|---|---|---:|---:|
| Training | Tom Godfrey 15, Hal Stead 15, Tony Valley 12, Dave Ruchpaul 9 |51|102|
| External development | Jo Bywater 15, Megan Lesle 15 |30|60|
| Secondary exposed regression | Will; three original recordings, nine strum clips |Not independent holds|40|

Training has 17 holds per class; external development has 10 per class, five per
instructor. The planned 60 training holds were reduced to 51 with independent
review before training, rather than treating repeated strums as additional holds.
All recordings from an instructor stay together. URLs, source hashes, stable and
release intervals, crops and exact input hashes are retained in the protocol and
manifest. Raw tutorials/crops stay local because reuse rights are unresolved.

Labels reflect explicit teaching and AI visual review, not human-verified sounded
notes or hidden contacts. Some G/D fingerings differ; Megan's exact C voicing is
uncertain. Reformations within the same lesson remain correlated, and five holds
per class/person give coarse recall estimates. Tony wide is low resolution;
Dave's source diagram obscures some close-up contacts. No model recovers occluded
pixels. An initial Dave practice thumb clipping and Dave close-up thumb/context
boundary error were discovered after scoring and are preserved as input-policy
limitations, not retroactively edited away.

External data is now exposed. MB remains an untouched reserve; GuiFiR official
validation/test assets remain unused. GuiFiR source mapping, string-order semantics
and possible pseudo-labels remain unresolved; it is not admitted chord data.

## Measured initial comparison

All methods below use identical data, with no smoothing or rejection. Counts are
hold predictions; neural probabilities are averaged across the two frames.

| Method | Correct /30 | Macro F1 | C /10 | G /10 | D /10 |
|---|---:|---:|---:|---:|---:|
| Matched appearance hand |9|.240|0|4|5|
| Frozen backbone + trained head |19|.556|1|8|10|
| Final-block fine-tuning |17|.452|0|7|10|
| Frozen context |10|.267|5|0|5|
| Fine-tuned context |10|.267|0|5|5|
| Appearance context |10|.167|0|10|0|
| Any constant class |10|.167|Only its chosen class|—|—|

Fine-tuned Jo: 7/15, F1 .376, C/G/D correct 0/2/5. Fine-tuned Megan: 10/15,
F1 .541, C/G/D correct 0/5/5. Frozen results are 9/15 (.481) and 10/15 (.634).
100% coverage here only means every supported-class example received a label;
unsupported chords, silence, transitions and confidence calibration are untested.

Promotion requires aggregate AND each-instructor macro F1 ≥.60 and every class
recall ≥.50; aggregate F1 must exceed every matched control by ≥.05 and each
instructor must beat each control. Initial success also requires fixed-budget
seed-582 confirmation. These are our evaluation choices, not course thresholds.
The initial model fails; no confirmation seed was run to search for a lucky result.

On the old 40 Will frames, fine-tuning gets 6/40, frozen 7/40 and matched appearance
3/40. Neural context gets 27/40. This is a nuisance-correlation warning, not a
useful chord model or proof that a specific background cue caused failure. V5's
17/40 uses older training data and is a retained reference, not a matched new-data
winner. It has not been scored on the new external set.

## Bounded framing correction: still rejected

The corrected fit uses the same holds, labels, seed, model, code and epoch grid.
Seven shared hand setups are reframed; six Dave close-up context inputs are
repaired to remove the thumb fragment. This is one framing/visibility intervention,
not a pure hand-scale causal test. All other context and old Will inputs stay fixed.
Unscored crop drafts are distinct from scored experiments; final inputs were
independently approved and committed before fitting.

| Corrected method | Correct /30 | Macro F1 | C /10 | G /10 | D /10 |
|---|---:|---:|---:|---:|---:|
| Matched appearance hand |13|.441|3|5|5|
| Frozen backbone + trained head |18|.479|0|8|10|
| Final-block fine-tuning |17|.450|0|7|10|
| Frozen context |10|.267|5|0|5|
| Fine-tuned context |9|.221|0|7|2|
| Appearance context |9|.154|0|9|0|
| Any constant class |10|.167|Only its chosen class|—|—|

Corrected fine-tuned Jo: 7/15, F1 .376, C/G/D correct 0/2/5. Megan: 10/15,
F1 .556, correct 0/5/5. All C holds still fail. Jo G03 improves but G04 regresses;
Megan C05 changes from one wrong label to another. The internal hand CV F1 rises
from .690 to .742, which again fails to predict external improvement.

Corrected old Will result: 14/40, F1 .173, **all frames predicted D**—exactly
constant D. The corrected 74-frame D runtime clip is consequently all D too;
that verifies the export path, not restored three-class recognition. Both numeric
gates and the exposed-development policy prevent promotion. No extra seed search
or second correction was run; keep V5/default and close this bounded pilot.

Full frame/hold tables, every instructor/control, confusion matrices, CV rows,
source/input hashes and independent audit records are in the complete result.

## Separate earlier evidence

| Earlier comparison on the exposed Will frames | Correct /40 | Decision |
|---|---:|---|
| V2 appearance, one tutorial instructor |12|Source-separated reference|
| V5 appearance, two instructors |17|Retained tutorial reference; G recall zero|
| V7 appearance, three instructors |10|Reject revision|
| Manual fretboard warp / HOG 3-NN |1 /3|Reject tested configurations|
| Frozen features 3-NN / linear SVM |12 /6|Reject; background control stronger|

The [model audit](MODEL_AUDIT.md) records source/neighbor dependence and repaired
runtime bugs. Repairs do not improve those historical recognition measurements.
A separate [assignment pose diagnostic](results/pose_checkpoint_diagnostic/README.md)
uses 24 frames and provisional AI fingertip references: the frozen assignment
U-Net achieves 4/62 tip hits versus MediaPipe's 21/62. Reject that frozen pose
checkpoint. It is not the supervised chord backbone, was not fine-tuned here,
and no downstream chord improvement follows from its output coverage.

The unchanged audio template checker gets 20/40 timestamps correct and abstains
on 20. It uses overlapping one-second windows/lookahead and is neither ground
truth nor a visual-fusion result. The tuner remains a separate selected-open-string
diagnostic, not polyphonic tuning during chords.

## Runnable product and checks

The rebuilt [V5 montage](results/supervised_chords_v1/retained_v5_demo/tutorial_transfer_demo.mp4)
fully decodes all 195 frames (6.52 seconds, H.264/AAC). G/C/D clips are edited
separately; this does not measure continuous transitions or latency. Wrong G
predictions are retained. Playback audio never enters the visual classifier.
Stored tabs are reference fingerings, not the exact notes played.

```sh
.venv/bin/python -B predict.py data/recorded_strums/clips/D_strum3.mp4 \
  --model results/supervised_chords_v1/retained_v5_demo/tutorial_edges.npz \
  --roi .45 .10 .83 .73 --window 1 --min-vote 0 --output scratch/new_v5_demo
```

The optional `.pt` path uses the same crop/resize/normalization as training and
names max-softmax explicitly as uncalibrated. It preserves legacy `.npz` inference
and the original five-class default. Known-input runtime exports verify execution,
not recognition on new people. The initial neural D clip is mostly predicted G.

The ordinary suite runs 60 tests (three Torch-only checks skipped there), with
eight separate CPU Torch tests covering the new path, grouped fit/score and a
synthetic end-to-end export. GitHub CI also runs the promotion-gate self-check.
Independent AI review reconstructs source/input hashes and recomputes metrics and
selection from saved rows. That review missed the initial crop defects; the audit
trail records both the miss and the correction rather than claiming infallibility.

## Next evidence and proposed responsibilities

1. A guitarist should confirm intended labels, visible contacts and voicing
   variants. Establish a feasible camera/visibility condition before more model
   tuning; if key contacts are hidden, more epochs cannot recover the evidence.
2. Acquire additional independent people and reformed holds under that agreed
   condition, preserving whole-instructor splits and a truly untouched evaluation
   set. Keep MB reserved until a new reviewed evaluation decision.
3. Freeze one new hypothesis based on this pilot, compare all classes and context/
   constant controls, then test unsupported inputs and a continuous progression.
   Measure transition timing, abstention and duration accuracy separately.

Proposed duties, to be confirmed: Amiel — data/labels; Sachith — representation/
model experiments; Will — evaluation/integration/report. These are future work
streams, not claims of member contributions to the automated experiments.

## TA discussion, course alignment and AI use

Confirm whether the narrowed C/G/D reference-fingering product has sufficient
scope, whether the rejected iterations are explained convincingly, and whether
constrained recording conditions or separately evaluated audio assistance are
appropriate next steps. Failed experiments do not guarantee grading credit.

[COURSE_REQUIREMENTS.md](COURSE_REQUIREMENTS.md) preserves the November 1 review
of the official instructions and clarification: November 20 midterm, December 6
in-person demo and December 10 final materials. These dates were not rechecked
in this experiment. Keep baseline/iteration evidence and at least three further
post-midterm iterations as described there; consult the course for changes.

Codex and its subagents searched sources, selected and visually reviewed holds,
wrote code/tests, executed experiments, independently recomputed evidence, and
prepared this brief and deck. Code, tests and text were copied directly from
AI-generated outputs. Will supplied the recorded clips. The group must review
labels, code and results and retain this disclosure in submitted work. Source
attribution, package versions and official pretrained-weight hashes are recorded
in the reproduction guide; downloaded tutorials are not redistributed.
