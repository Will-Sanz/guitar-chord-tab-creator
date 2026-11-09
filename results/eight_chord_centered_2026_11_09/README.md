# Model 8 and the final new-source comparison

**Reject model 8; retain model 7 as the experimental eight-class demo profile.** Neither replaces the guarded three-class baseline. Both were frozen before the Marty comparison; choosing between them afterward uses that source for selection, so it is no longer an untouched future test.

Model 8 standardizes training/inference with the same frozen detector-centered crop and adds a reflected training view. It fine-tunes all image blocks from model 7 for six fixed epochs on 2,567 native fields. Known-chord training fields without a detected hand are logged/excluded; other-chord negatives remain. Every evaluation frame stays in its original partition and missing hands count as unknown. No exact crop duplicates were removed. The interrupted partial attempt saved no checkpoint; its fixed-seed restart matches the first two reported losses and produces one final model change. See [pre-fit protocol](../basic_chords_2026_11_09/PROTOCOL_CENTERED.md), `interruption.json`, `data_audit.json`, `losses.json` and `artifacts.json`.

| Matched evaluation | Model 7 | Model 8 |
|---|---:|---:|
| Marty teaching moments, new before this comparison | **14/16 windows** | 4/16 windows |
| Same Marty frames, before averaging pairs | 25/32 | 8/32 |
| Repeated Good Guitarist windows | 9/16 | 9/16 |
| Released performer video holds | 61/80 | 71/80 |
| Original tutorial holds | 24/30 | 23/30 |
| User-directed whole-source exclusion | 15/15 | 15/15 |
| Repeated Will frame audit | 2/40 | 11/40 |

On Marty, model 7 gets G/C/D/A/E/Am 2/2 each and Em/Dm 1/2 each, meeting the declared small-pilot target. Model 8 only gets G/D 2/2. On Good Guitarist, both still get C/Em/Am 0/2. This is strong source dependence, not broad eight-chord reliability. Model 8's full supplied-clip results in G/C/D/Em/Am order are 1/10, 0/11, 11/13, 2/12, 0/11; every error is retained. Its CPU preprocessing/detection/inference p95 is 62.8 ms, excluding video decoding and UI.

The Marty protocol uses two public lessons, one instructor, 16 short windows and 32 frames. Exact inputs were reviewed against teaching speech before any chord inference. The first unscored preparation included hand-release frames; its receipt and correction remain. Final windows last **0.2 seconds**, often within the same held shape, and are highly correlated. They do not test sustained recognition, transition timing or independent performances. No diagram/text enters the crops. Labels are provisional AI visual/caption review, not human-verified contacts or exact sounded voicings. No known Marty teaching video enters admitted training, but photo-person overlap is unresolved.

`MARTY_PROTOCOL.md`, `marty_inputs.json`, `marty_review.json` and `marty_freeze.json` retain selection, hashes and freeze order. `marty_predictions.json` retains every frame/window probability, unknown and grouping; `marty_results.json` retains both full confusion matrices. `predictions.json`/`results.json` contain the separate repeated-development checks for model 8. Run `python -B results/eight_chord_neural_2026_11_09/recheck.py` for an independent standard-library recount of all metrics, checkpoint hashes, averaging and decisions. Downloaded media stay local and are not redistributed.
