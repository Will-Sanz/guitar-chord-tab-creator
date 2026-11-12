# Strongest image-model failure repair — November 12, 2026

**No improvement: frozen baseline17/27, correction heads17/27, targeted visual fine-tune17/27, and one validation-equivalent calibration diagnostic17/27. Website unchanged.** These are the same exposed27 development holds, exactly3perchord, not a fresh final or population estimate.

## Failure analysis

The frozen aligned ConvNeXt checkpoint2219dbfa is reproduced before fitting any correction. G/D/A are each3/3; E/Em/Am each2/3; C/Dm each1/3; F0/3. All3 F holds are confidently calledC (approximately.80/.84/.92). Dm errors areD andF. C failures areunknown andEm, rather than the reciprocalF confusion. `failure_analysis.json` retains all10 errors and top-three probabilities.

Original/canonical C/F andD/Dm grids were visually reviewed for all3 performers. Several views contain little fingertip detail, and the F demonstrations include compact shapes rather than one universal full-barre appearance. No evaluation image, chord label or membership was changed. This review does not establish verified finger contacts or a definitive cause for every error.

## Targeted changes

1. **Small image-only corrections.** Preserve the17/27 model exactly as fallback. Extract its global and2x2 spatial features from higher-detail native hand fields, using3131 existing training fields. Fit F-versus-other andDm-versus-other RBF heads. Six known creators are held out from new head fitting; gamma1/ridge1 fixed, only global/spatial and thresholds.5/.7/.85/disabled compared. Select zero false-positive non-target hold calls, then target recall. F selects global/.7 (3/6 target holds,0/42 false-positive holds); Dm global/.85 (2/5,0/43). Initial backbone exposure to some of these creators makes this head-selection validation, not a fully unseen-person backbone test.
2. **One actual visual fine-tune.** The frozen features do not resolve the development confusions, so train a separate copy's final ConvNeXt stage and two conditional image heads. Initialize their logits to the original F-minus-C andDm-minus-D odds; freeze the first6 feature modules.120 steps×6 images:2F,2Dm,1C/D hard negative and1other negative, source/capture weighted. AdamW3e-5 final stage/3e-4 heads, two BCE losses withpositive weight2. No keypoint classifier or audio enters prediction. Rotation, reflection and brightness augmentation only.
3. **Calibration tie diagnostic.** On the adapter validation holds, thresholds.5 through.85 make equivalent decisions; the initial conservative tie-break selected.85. One fixed follow-up prefers standard.5 only when it preserves zero false-positive holds and target recall on that same validation set. It is a post-pilot diagnostic, not an independent test or threshold sweep. It also leaves development17/27.

All corrections are narrowly gated: only an originalC prediction may becomeF; only originalD/F may becomeDm. Gates use the ORIGINAL predictions, preventing cascades. Unrelated decisions remain exact fallback. Full nine-chord evaluation still includes every failure and unknown.

The neural adapter holds out both complete Jared/YB training-side creators from its gradient updates (180 fields/18 holds). Each target has2 positive calibration holds. Thresholds/checkpoint are chosen there at40/80/120 steps, never on the27 development labels. Some calibration people were exposed during older backbone training, and anonymous-photo identities remain unresolved. Selection at120 steps supports1/2 F and1/2 Dm holds with zero non-target false positives. Training loss falls to.015, but validation does not generalize enough to correct the target videos.

## All nine chords

| Chord | Frozen strongest model | Targeted corrections |
|---|---:|---:|
| G | 3/3 | 3/3 |
| C | 1/3 | 1/3 |
| D | 3/3 | 3/3 |
| A | 3/3 | 3/3 |
| E | 2/3 | 2/3 |
| Em | 2/3 | 2/3 |
| Am | 2/3 | 2/3 |
| Dm | 1/3 | 1/3 |
| F | 0/3 | 0/3 |

All135 frame labels are unchanged in these trials. On the actual failed F videos, fine-tuned expert scores average only.002/.001/.006. The standard-threshold check therefore confirms that this failure is not solved by relaxing confidence. The currently available examples/objective/crops have not produced a transferable F/Dm correction in this bounded experiment; this does not establish that the task has a60%ceiling or that better training is impossible.

## Cost, checks and decision

Feature extraction33seconds; small-head fitting10seconds; one neural fine-tune24seconds total including its checks, below its240second cap. No new media download, paid compute or author/account contact. An initial feature-preparation attempt stopped at an unsupported GPU7x7→2x2 pooling operation before fitting; the tiny feature map is pooled onCPU on retry. The dataset helper was shared with the adapter and checked against frozen row manifests.

Three focused tests pass: unrelated-class preservation, exact disabled fallback/invalid input rejection, and original pairwise-odds initialization. Safe checkpoint/hash checks and cold reload reproduce all135 development probabilities for every variant. Real-frame CPU/MPS replay spans all3 performers plus the lastF field; maximum probability difference3.88e-7. No website files/inference assets changed, so browser tests were not rerun. No new performer/historical benchmark was opened after the candidate failed the primary improvement gate.

`decision.json` rejects promotion. Code, declarations, training histories, complete predictions and verification are recorded. Images, review grids, feature arrays, RBF centers and neural weights remain local/ignored. This is a completed negative experiment, not a claimed repair of the remaining errors.
