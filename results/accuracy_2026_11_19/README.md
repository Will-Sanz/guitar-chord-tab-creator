# Broader-performer training attempt — November 19, 2026

**Result: no improvement. The fine-tuned candidate scores 9/27 on the development holds versus 14/27 for the website model under the same local pipeline. It is rejected; the website model is unchanged. The new fresh test set stays sealed (never scored).**

## Why this attempt

The 17/27 (63%) ConvNeXt checkpoint and its ~3,100 training crops are gitignored and exist only on the original author's machine, so they could not be reproduced from a clean clone. This attempt rebuilt everything from public YouTube lesson videos in a fresh checkout, testing one hypothesis: *many more distinct performers* (prior work had about six known video creators) would reduce the performer-appearance bias documented in earlier reports.

## What was built

| Piece | File |
|---|---|
| Hold-level scoring (5 frames at 5 Hz, averaged, .4 cutoff — same as `balanced_nine_2026_11_11/PROTOCOL.md`) | `accuracy_eval.py` |
| Chapter-labelled frame extraction with MediaPipe fretting-hand boxes | `scripts/acc_extract.py` |
| Visual review sheets (training crops, evaluation holds, raw contact sheets) | `scripts/acc_review_crops.py`, `scripts/acc_hold_sheet.py`, `scripts/acc_contact_sheet.py` |
| Training with randomized user-like crops around the hand, chord- and performer-balanced sampling; warm start from the deployed MobileNetV2 | `accuracy_train.py` |
| Frozen-backbone + small-head variant (written, not completed) | `accuracy_fast.py` |
| Website-compatible ONNX export (10 logits, fixed `unknown`) | `scripts/acc_export_onnx.py` |
| One-shot final comparison against `web/nine-chords-f-route.onnx` | `scripts/acc_final_eval.py` |

## Data

- **Training:** 63 lesson videos downloaded; after visual crop review, **4,673 frames from 29 performers** (`train_segments.json`, `crop_review.json`, `training_data_summary.json`). 6–11 performers per chord. Labels come from chapter titles plus visual review of crop sheets; they are provisional and still noisy (gesturing and strumming-hand frames remain in some segments). Raw media were deleted after the run.
- **Development (selection only):** the existing 27 exposed holds (Couch / Fitchett / Stuart), rebuilt from their recorded URLs, windows and ROIs (`dev27_spec.json`).
- **Fresh test (sealed):** 52 holds from three performers never used anywhere in training — SIFF Guitar (18), Andrew Smith Music (18), Relax and Learn Guitar (16, no F). Timestamps and text-free ROIs were chosen from contact sheets before any model ran on them. `test_spec.json`, SHA-256 `5a97923a…c529`. **No model has been scored on it**, so it remains a valid final test for a future candidate.

## Results (27 development holds)

| Model | Dev holds | Notes |
|---|---:|---|
| Website model, re-run locally from re-downloaded videos | **14/27** | Repo record is 15/27; one hold flips because YouTube's current encode differs from the original file. |
| Deployed MobileNetV2 weights loaded into the new 9-class head, no new training | 14/27 | Sanity check of the warm start. |
| Warm-start MobileNetV2 fine-tune, 4×200 steps, 20 min on Apple M1 Pro | 11 → 8 → 10 → **9/27** | `mnv2_warm_history.json`. Rejected. |

Per chord at the final epoch: G 2/3, C 0/3, D 2/3, A 2/3, E 2/3, Em 0/3, Am 0/3, Dm 1/3, F 0/3. Eight holds fell below the .4 cutoff (unknown).

## Diagnosis

On a 400-frame sample of its own training frames (evaluation-style crops), the candidate reaches **90%**; on new performers it reaches a third. That is the same source-linked appearance bias the earlier reports found: the network separates teachers' hands, guitars, lighting and backgrounds faster than finger shapes. Twenty-nine performers with noisy chapter labels did not overcome it in a short fine-tune. An earlier ConvNeXt-Tiny run was stopped by request before finishing, and the frozen-DINOv2 head (`accuracy_fast.py`) was not completed; neither produced a result.

## Suggested next steps

1. **Cleaner labels before more data:** filter frames to "hand on the fretboard, chord formed" (e.g. require fingertip landmarks over the neck region) instead of whole chapters.
2. **Appearance-invariant input:** feed hand-landmark geometry plus a tight fingertip crop rather than wide RGB context, or train with an explicit performer-adversarial or grouped-contrastive objective.
3. Score any qualifying candidate **once** on `test_spec.json` with `scripts/acc_final_eval.py`, alongside the website model.

## Reproduce

Python 3.10 with `requirements.txt` in this folder. Download each `url` in the spec files with yt-dlp (720p video only) into `scratch/acc19/videos/` (dev videos into `scratch/balanced_nine_20261111/`), then run `scripts/acc_extract.py`, `accuracy_train.py --arch deployed_mobilenetv2 --epochs 4 --steps 200 --lr 1e-4 --out <dir>`. Video sources keep their original YouTube terms; no media are stored in this repository.

No website files changed, no paid compute was used, and no assignment files were touched. AI assistance (Claude) wrote the scripts, chose and reviewed labels and crops, and ran the experiments; labels are AI-reviewed teaching-video labels, not human-verified annotations.
