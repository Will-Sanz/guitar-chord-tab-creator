# Why fingertip gains did not improve chords — November 12, 2026

**An information-loss repair helps the weak landmark pipeline, but does not improve the best image model. Website unchanged.** All comparisons use the same 27 exposed development holds, three per chord, with all unknowns/failures retained. This small reused set does not establish a general 60–63% ceiling or population accuracy.

## Diagnosis backed by saved predictions

1. **The gain was on photo landmarks, not video chord recognition.** FreiHAND's strict photo fingertip recall rose21.3%→29.0%, leaving most annotated fingertips outside the quarter-string tolerance. There is no verified video fingertip/contact ground truth here, so improved localization on our guitar videos has not been established. Anatomical tip coordinates are also not a label saying which string is being pressed.
2. **The downstream head discarded appearance.** It received441 generic-joint features and62 marker coordinate/confidence values, with no RGB image features. Better coordinates cannot provide all the visual evidence that head omits. Coordinate normalization alone is not a verified contact decoder. The nominal marker share of its averaged concatenated distance is62/503; this dimensional fraction is not a measured causal attribution.
3. **The small head memorized its training captures.** Recomputed resubstitution is48/48 training holds, versus4/27 development at the fixed cutoff and8/27 raw argmax. Eighteen development holds fall below cutoff. Thus confidence tuning alone cannot solve the poor generalization. This head used477 fields from48 holds/six known creators while existing broader chord-labeled inputs were available. Fields are correlated, not independent performers.

`diagnosis.json` retains exact recounts and the prior feature/head hashes. These findings establish concrete pipeline weaknesses, not that all remaining causes are known or that a better dataset is unnecessary.

## Repair and controlled retest

Reused2,514 existing known-chord fields plus477 reviewed licensed video fields:2,991 training fields total, same labels and unchanged development set. No new data download, audio, neural-network training or paid compute. The image encoder and fingertip detector are frozen/hash-checked. Image features come from the retained MobileNetV2 encoder; joints/markers are the same coordinate stream as the previous trial.

Controls disentangle broader data from restored appearance. Separate training-only normalization is fitted inside each fold. Fixed gamma1/ridge1 compares geometry alone, RGB alone and equal additive RGB/geometry kernels. An additive kernel lets one unreliable view avoid vetoing a useful match in another view. Six named video creators are held out from fitted chord heads; legacy photo people remain unresolved, so this is not globally person-disjoint. RGB versus additive selection is frozen on training-side balanced hold accuracy, preferring RGB on ties; geometry is an ablation control, not a selectable repaired candidate.

| Comparison | Development correct |
|---|---:|
| Prior small coordinate-only head |4/27|
| Broader data, geometry only |6/27|
| Same broader data, restored RGB |10/27|
| Same data, additive RGB/geometry (CV-selected candidate) |10/27|
| Existing stronger aligned ConvNeXt, reproduced |17/27|
| One fixed80% strong image /20% repaired-head combination |16/27|

The controlled geometry6 versus RGB/additive10 supports restoring appearance. Broader data alone helps less in this test. The stronger-model probe uses one declared fixed blend, not a weight sweep; its baseline was already selected on these development examples. It is a diagnostic, not independent evidence. The17/27 image model is reproduced from its frozen checkpoint and exact canonical input cache before mixing. The weaker repaired head must not replace it.

## All nine chords

| Chord | Broader geometry | Repaired selected head | Strong image control | Fixed late fusion |
|---|---:|---:|---:|---:|
| G | 2/3 | 3/3 | 3/3 | 3/3 |
| C | 0/3 | 0/3 | 1/3 | 1/3 |
| D | 1/3 | 2/3 | 3/3 | 3/3 |
| A | 0/3 | 3/3 | 3/3 | 3/3 |
| E | 1/3 | 1/3 | 2/3 | 1/3 |
| Em | 1/3 | 0/3 | 2/3 | 2/3 |
| Am | 0/3 | 0/3 | 2/3 | 2/3 |
| Dm | 1/3 | 1/3 | 1/3 | 1/3 |
| F | 0/3 | 0/3 | 0/3 | 0/3 |

## Decision, checks and cost

Reject promotion: repaired10/27 is below website15/27 and existing research17/27. Fixed late fusion regresses the stronger control17→16. A one-hold retrospective advantage over the website control does not establish reliable improvement, and there is no new performer test. No website source or inference asset changed; no browser checks were run.

Extraction took21seconds locally, followed by6.8seconds of CPU fitting for the fixed ablations; the stronger control required inference only. No new neural fit or paid compute. Frozen inputs/model hashes, exact training/development pixel disjointness and per-chord denominators are checked. Cold-reloaded kernels reproduce all135 frame probabilities per model, and the stronger image checkpoint reproduces its saved predictions. Five focused tests pass. The input caches, centers and weights stay ignored; code/protocol/predictions/decisions are on GitHub.

This narrows the work: evaluate a model that retains image evidence and learns finger/string interaction, with actual localization checks on unseen guitar video. Another generic-hand pretraining score or many near-duplicate chord frames would not demonstrate that improvement. No claim that90% is impossible—or that it has been achieved—is justified by these results.
