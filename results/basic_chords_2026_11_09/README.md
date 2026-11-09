# Eight-chord expansion: model changes 1–2 rejected

The upload website is implemented and pushed separately. This report counts only actual fitted model changes; website/export/smoothing work and the source exclusion count as zero model iterations. Historical report tabs remain an archive, not an iteration-count claim.

## Source exclusion requested by the user

Remove the entire disputed Megan Lesle source from the active tutorial benchmark (all C/G/D: 15 holds / 30 frames), preserving original labels, predictions and scores. The unchanged leading three-chord model is 25/30 on the original benchmark and 15/15 on the filtered subset (C/G/D 5/5 each). This is a post-score scope decision and a smaller evidence set, not a model gain or newly blind test. The old source audit does not confirm a different chord label. See `source_exclusion.json`.

## Actual model changes

| Model change | Training change | Matched result | Decision |
|---|---|---|---|
| 1 | Same 441D finger features; fit nine outputs and restore A/E/Em/Am/Dm labels from previous other-chord rows | Photo validation known chords 19/42; original tutorial 15/30, filtered 7/15; Will 2/40 | Reject |
| 2 | Add frozen MobileNet image context and 700 pinned Keck training images; fit a new nine-output kernel head | Photo validation known chords 5/42; original tutorial 9/30, filtered 0/15; Will 0/40 | Reject |

All exact per-class outcomes, unknowns and confusion matrices remain in both result directories. Neither expansion is a useful replacement. The first dataset has 1,526 native fields (1,469 usable joint fields); the second has 2,226 fields. Added rows are 120 each of A/E/Em/Am/Dm and 100 source None examples, not 700 independent performers. Input/source/model receipts are retained; raw imagery stays ignored.

The second change modifies data and representation together; it does not isolate the effect of either. Large source-correlated frame counts and pretrained image features do not establish transfer. The next declared training work uses new performance-video supervision and retrains the image network; see `PROTOCOL_NEURAL.md`.

## Reproduce with existing cached source data

Run `train_basic_chords.py prepare`, `fit`, `score` in that order. For the second fit, first run `scripts/download_basic_chords.py`, then `train_basic_chords_rgb.py prepare`, `fit`, `score`. Original cached TA/Albert training data are required. Commands refuse to overwrite the preserved outcomes. `python -B results/basic_chords_2026_11_09/recheck.py` independently verifies both prediction ledgers, confusion, F1 and checkpoint hashes.

Data sources and limits: [Albert](https://github.com/LincLabUCCS/Albert/tree/5d4a447eda666c6010b0ecee5f49416d1ea910f2), [Keck](https://github.com/manuelkeck/Guitar_Chord_Classifier/tree/4119743ef90f8769a950e15a9a3e6967e476ebcc), [HF](https://huggingface.co/datasets/dduka/guitar-chords/tree/4781653699f22293e7ee6109871565595737b1a5), plus the preceding TA tutorial pool. Source labels are provisional; photo person identities and near-duplicates remain unresolved. Albert/Keck have no verified standalone dataset license; local educational research only, no raw redistribution. The model heads contain derived feature vectors, not original pictures. Source/data rights must be reviewed before wider redistribution.

AI disclosure: Codex prepared the website, data acquisition, training code, model fits, checks and this report. A human guitarist has not verified every label, chord voicing or contact.
