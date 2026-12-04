# Balanced nine-chord new-source pilot — November 11, 2026

**Current website model across all three new-source performers: 15/27 holds
correct (55.6%), with exactly three holds per chord; F is 0/3.** The unchanged
control scores 3/9 on Couch and 6/9 each on Fitchett/Stuart. The combined baseline
is recorded in [baseline_all_new_sources.json](baseline_all_new_sources.json).
Couch later trains only the candidate, so its examples are excluded from the
paired candidate final test, never counted as new candidate successes.

**On the reserved before/after comparison, the website model is 12/18 (66.7%).** The balanced final set
contains all nine chords, exactly two holds per chord, from two reserved teaching
performers. One additional new performer supplied failure-analysis/adaptation
examples and is excluded from this final score. **F is 0/2 on the final sources.**

The single budget-capped adaptation scores **8/18 (44.4%)** and is **rejected**.
The website and its model remain unchanged. This result does not justify the
earlier 85% performer-specific score as expected website accuracy.

## Design and admission

| Source | Role | Holds / frames | Reference |
|---|---|---:|---|
| Guitar Couch Lessons | Failure analysis, then adaptation training | 9 / 45 | [Nine beginner chords](https://www.youtube.com/watch?v=Qan-YF9vXbc) |
| Mark Fitchett / Online Guitar Lessons | Final evaluation only | 9 / 45 | [Nine essential chords](https://www.youtube.com/watch?v=-qCZ222hZa8) |
| Matthew Stuart / Guitar Nutrition | Final evaluation only | 9 / 45 | [First nine chords](https://www.youtube.com/watch?v=E0IwtVlRDcw), [creator's lesson](https://guitarnutrition.com/blog/your-first-9-guitar-chords-are-easy-when-you-know-these-tricks) |

The video IDs were absent from prior admitted sources; the three sources do not
match known training-instructor IDs. Anonymous training photographs lack reliable
person identities, so global person independence cannot be guaranteed. Describe
these as **new known video performers/sources**, not verified disjoint identities
across every public photograph.

All nine labels are G/C/D/A/E/Em/Am/Dm/F. Each person supplies one completed,
sustained one-second shape per chord, sampled at 5 Hz. Five probabilities are
averaged for one hold decision with the existing .4 cutoff; unknown output counts
as an error. The 90 final frames are correlated within 18 holds, not 90 independent
performances. A constant-class predictor scores 2/18 (11.1%).

Titles/chapters and visual inspection establish provisional intended labels.
Input crops exclude displayed chord names and diagrams. The draft review caught
chart dissolves, incomplete examples and camera cuts; these were corrected
**before any classifier inference**, with the original preparation receipt retained
in [pre_inference_review.json](pre_inference_review.json). Exact first/last crops
of all 27 final admitted windows were reviewed again. Pixel hashes exclude exact
overlap with the existing 3,157-field cache and with optimization inputs.

[admitted_sources.json](admitted_sources.json) pins URLs, times and video/metadata
hashes; crop rules are in the [archived source](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/3a5bea50b4ae806ae2409df993981cf4aafadc06/balanced_nine.py), while private row/input cache hashes
are in [input_freeze.json](input_freeze.json). Raw footage, captions and visual
galleries remain local and ignored. F includes a small F fingering and a barre F;
both are F chords, while exported reference voicing remains separate from what
the player physically used. No capo or chart-only frame was admitted.

## Before / after on untouched final sources

| Model | Fitchett | Stuart | Balanced holds | Frame diagnostic |
|---|---:|---:|---:|---:|
| **Current deployed control** | **6/9** | **6/9** | **12/18 (66.7%)** | **59/90 (65.6%)** |
| Existing frozen nine-class diagnostic, adaptation parent | 3/9 | 3/9 | 6/18 (33.3%) | 30/90 (33.3%) |
| New four-epoch adaptation | 5/9 | 3/9 | 8/18 (44.4%) | 39/90 (43.3%) |

| Chord | Current website | Adapted candidate |
|---|---:|---:|
| G | 2/2 | 2/2 |
| C | 2/2 | 1/2 |
| D | 2/2 | 2/2 |
| A | 2/2 | 2/2 |
| E | 1/2 | 0/2 |
| Em | 1/2 | 0/2 |
| Am | 1/2 | 0/2 |
| Dm | 1/2 | 1/2 |
| F | **0/2** | **0/2** |

The deployed model's final misses are Fitchett E->Am, Em->A, F->C, and Stuart
Am->E, Dm->C, F->Am. The earlier 11/12 F holds therefore do **not** establish
transfer of F recognition to new performers. These are observed errors; the
experiment does not isolate whether pose, voicing, image resolution, crop scale,
camera angle or source-linked appearance causes each error.

## What was changed, and why it was rejected

On Couch, both frozen models initially score 3/9. The deployed model misses
C/D/Em/Am/Dm/F, often confidently confusing related shapes. Those failures alone
guided the declared recipe: replay 2,621 original admitted training fields plus
45 Couch frames, retaining class/source/capture balance, doubling the six missed
classes' weights and normalizing mean weight to one. Start from the existing
nine-class diagnostic, freeze early features, and train the last feature blocks
and classifier for **four fixed epochs**, with mild field-preserving affine,
brightness/contrast and 25% grayscale augmentation. No checkpoint/threshold search.

Training took **75 seconds on the local Mac GPU**, with no paid cloud compute.
The full recipe was committed in `8f94590` before fitting. The candidate and code
hashes were frozen before **any** Fitchett/Stuart model output was opened. The
two final sources were scored once with all three frozen models. There was no
retuning after seeing these results.

Adaptation improves its parent from 6/18 to 8/18, but remains worse than the
deployed control at 12/18. It regresses on both final performers and loses C/E/Em/Am
successes. Every declared improvement gate fails. **This is not a successful
improvement to the website model.** The checkpoint is preserved as a rejected
research result, not deployed. Historical regression checks were not run for a
candidate that had already failed the new-source gate.

## Reproduction and verification

Run the original verification commands from the archived revision. Use a Python
environment with the dependencies in its `requirements-web.txt` for the model self-check.

```sh
git worktree add --detach ../fret-experiment-history 3a5bea50b4ae806ae2409df993981cf4aafadc06
cd ../fret-experiment-history
python balanced_nine.py selfcheck
python3 results/balanced_nine_2026_11_11/recheck.py
```

The first checks balanced denominators, constant-class control and unknown
rejection. The independent standard-library recount checks every confusion
matrix, frame/hold probability average, class support, cutoff, model/protocol hash
and promotion decision. The archived GitHub workflow ran the recount.

To repeat in the historical checkout using retained local source caches and a new output location, run
`balanced_nine.py prepare`, review the exact input gallery, `baseline`, `fit`,
then `final`. First-run guards prevent overwriting frozen evidence. The original
protocol hash is preserved in [PROTOCOL_INITIAL.md](PROTOCOL_INITIAL.md); the
failure-driven recipe is explicitly appended in [PROTOCOL.md](PROTOCOL.md).
The original training caches and three videos are required; media are not
redistributed by this repository.

## Limits and next evidence needed

This is a **small balanced pilot**, with only two final performers and two holds
per chord. It tests clear, manually cropped held shapes, not continuous uploaded
performances, transitions, unknown chords or arbitrary recording conditions.
Labels were visually reviewed with teaching references, not independently
human-verified. Do not present 66.7% as expected accuracy across users.

Further adaptation needs more distinct labeled performers and F voicings, plus a
fresh untouched final reserve. The current final set is now exposed and must not
be reused to tune another candidate while being described as blind. We stopped
after the one declared fit to respect the low-budget request; no paid GPU,
additional architecture sweep or website deployment was performed.
