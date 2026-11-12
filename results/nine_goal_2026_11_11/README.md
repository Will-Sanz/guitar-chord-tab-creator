# Nine-chord improvement work, ongoing

Latest: [target the strongest image model's F/C and Dm failures](strong_image_repair_2026_11_12/README.md). Narrow correction heads, one actual visual fine-tune and one calibration-tie diagnostic all retain17/27. No improvement or website change; all9 chords/per-class supports preserved. No paid compute.

Latest: [pipeline diagnosis and context repair](chord_context_repair_2026_11_12/README.md). Restoring discarded RGB and broader training improves the weak landmark path4→10/27; data-only geometry control6/27. Strong image control17/27, fixed blend16/27. Rejected for website promotion; no fresh performer test or paid compute.

Latest experiment: [bounded FreiHAND pretraining](freihand_pretrain_2026_11_12/README.md), 512 distinct training samples versus matched extra guitar training. Both score4/27. Strict photo localization improves but nine-chord accuracy does not; no website promotion. Combined local training136seconds, paid compute zero.

Latest research: [better annotation-source search](annotated_data_search_2026_11_12/README.md) identifies task-matched CC BY fingertip/grid candidates but no new anonymous guitar export; generic FreiHAND is available with research-only terms. No new data admitted, fit or accuracy gain in this search. No website change.

Latest: [our trained two-stage finger/string/fret detector](finger_string_fret_2026_11_12/README.md) improves photo localization but stays5/27 on the nine-chord comparison, matching its old-detector control. Twelve local epochs, no paid cloud compute; rejected for website promotion.

**The >90% target has not been reached. No independent final test has opened and the website model has not changed.** All results below use the previously exposed three-performer development set: 27 holds, exactly three per chord. Training accuracy and these development scores are not representative website guarantees.

November 12: [completed C/G/D scaling, manual-reference pilot and pretrained-model research](RESEARCH_AND_SPECIALISTS_2026_11_12.md). New routed approaches score 7–9/27; released visual CNN 4/27. None qualifies for promotion. Approximate manual references do not improve the small training-only E/Am diagnostic; precise nut/third-fret calibration remains untested.

| Approach | Development result | Decision |
|---|---:|---|
| Unchanged website control | 15/27 | Retained |
| ConvNeXt with additional native F photographs | 11/27 | Stopped after 8 completed epochs; rejected |
| ConvNeXt with five additional licensed performers | 16/27 | Completed 16 epochs; rejected |
| ConvNeXt with canonical hand crops | 17/27 (63.0%) | Stopped after 5 completed epochs; retained for research only |
| Same checkpoint with native-resolution crops | 16/27 | Rejected |
| Spatial ConvNeXt head | 7/27 | Completed 12 epochs; rejected |
| Cross-performer contrastive ConvNeXt | 16/27 | Completed 10 epochs; rejected |
| ConvNeXt with grouped public photos | 16/27 | Completed 8 epochs; rejected |
| Fine-tuned DINOv2 with corrected minor/F data | 13/27 | Completed 10 epochs; rejected |
| Retained ConvNeXt with corrected licensed minor/F data | 15/27 | Completed 8 epochs; rejected |
| Estimated 2D/3D hand relationships | 9/27 | Rejected |
| Frozen DINOv2 features | 2/27 | Rejected |
| Frozen DINOv2 with canonical hand crops | 4/27 | Rejected |

The hand-feature and frozen-transformer comparisons took approximately 140 and 92 seconds on local CPU, respectively. Local GPU handles neural-network training. No paid cloud training was used.

## Data actually added

- 33 original F photo groups from the pinned public mirror, excluding all published valid/test groups and keeping only one augmented file per original stem. Source content hashes verified; upstream CC BY/Public Domain provenance and its limitations are in [PROTOCOL.md](PROTOCOL.md).
- 260 video frames from **26 holds across five additional known performers**, explicitly marked Creative Commons Attribution / reuse allowed on their video metadata. All nine target chords are represented. See [exact source attribution, sampling and crops](licensed_expanded_sources.json) and [admission review/corrections](licensed_expanded_input_review.json). These are correlated frames, not 260 independent demonstrations.
- Expected training sampling mass is equal per output class (nine target chords plus unknown), with balancing inside each class by corpus and group. Native field counts differ; the balanced development evaluation has equal observed supports.

Published diagrams, chord-name overlays, camera cuts and incomplete finger-placement examples are excluded. Labels are provisional AI-reviewed teacher demonstration labels, not independent expert annotations. Anonymous legacy public-photo identities remain unresolved; this does not establish global person independence. Original media and candidate weights remain local; GitHub records code, hashes, predictions and decisions.

An independent, untrained audio-template diagnostic supports 12 of the 26 admitted training holds and supplies no strong contradictory candidates. Speech/silence leaves the other holds unconfirmed, not disproven. Audio is annotation screening only and does not enter prediction. A complete nine-lesson Creative Commons series from YBPlaysMusic supplies 90 admitted RGB fields from nine reviewed holds, exactly ten per target chord. These replace the earlier ten-frame F-only seed in subsequent fits. An additional Andy Guitar F demonstration supplies ten fields from one hold. The latest fit therefore uses 3,004 training fields, including 350 licensed video fields from 35 holds across five known creators. Admission receipts preserve crops, timestamps, hashes and review decisions. Audio never enters prediction.

The user confirmed vision-only recognition and continuation without Roboflow. Public no-login image sources are being screened; no new data is admitted solely on a provider label or model agreement.

## Reproduction

Use the existing Torch/torchvision/OpenCV/SciPy training environment. The media downloader additionally needs `yt-dlp==2026.10.26` and Node for YouTube extraction. Acquisition/preparation precedes fitting:

```sh
python scripts/download_nine_goal_assets.py
python licensed_teacher_data.py download
python licensed_teacher_data.py prepare
```

Exact pixel cache review and `licensed_expanded_input_review.json` are required before fitting. Do not manufacture an admission receipt for changed inputs. The original ConvNeXt run's immutable implementation is Git commit `224c930`; the expanded implementation/declaration starts at `f53cb21`. Prior experiment preparation is required for the legacy inputs.

```sh
python nine_goal_train.py --teachers
python nine_goal_pose.py
python nine_goal_dino.py
```

These commands refuse to overwrite recorded experiments. The first neural run intentionally stopped early; its original declared maximum 24 epochs should not be mistaken for 24 completed epochs. [Protocol and promotion conditions](PROTOCOL.md) govern any new independent evaluation and website release.

## Latest additions and verification

The public Nathan Smallcalder Kaggle v1 collection reports ODbL/Database Contents licensing. Its 4,732 files yield 1,475 training candidates after one variant per filename group and exact prepared-pixel deduplication; B is excluded and Em/Dm are absent. Three seeded contact sheets (126 fields) were reviewed. Actor identities and individual original image provenance remain unresolved, so these photos cannot establish performer independence. Raw images are not redistributed. See `public_photo_freeze.json` and `public_photo_review.json`. The eight-epoch comparison uses 4,479 fields and equal observed class counts in every training batch; best16/27 is rejected.

A further127fields from13reviewed holds add licensed Tamil Guitar Lessons minor/major examples and Yourguitarguide partial F variants. Source-specific licenses, exact hashes/crops, all admitted indices and rejected proposals are retained in `minor_F_*`. In particular, two proposed F holds were excluded after counting frets: the F-shaped barre was at the third fret (G major). Released-finger practice frames were also excluded. Evaluation labels/membership were unchanged. Total available training input is4,606fields, including477licensedvideo fields from48holds across6knowncreators.

`nine_goal_dino_finetune.py` compares the cached Apache-2.0 DINOv2 ViT-S/14 model with its last four blocks fine-tuned after two head-only epochs. This differs from the earlier frozen-feature probes. Ten declared epochs, one example per output class per batch, RGB-only inference, source/input/code hashes, gradient-freeze assertions and all27developmentholds are retained. No independent final or website promotion yet.

The transformer checkpoint strictly reloads, verifies the ten-label order, and matches saved MPS probabilities on eight CPU-recomputed fields (maximum absolute difference2.95e-6). A fixed equal-weight average of the three frozen ConvNeXt candidates scores16/27; no ensemble weights or per-case routes were tuned. Removing the unknown cutoff alone gives only18/27 for the retained canonical candidate, so confidence calibration alone cannot meet the target.

The completed targeted eight-epoch comparison (`nine_goal_contrastive.py --minor-f`) uses3,131fields: the prior3,004-field reviewed base plus127corrected licensed minor/F fields. It excludes the additional1,475-photo collection, trains only the last ConvNeXt stage and classifier at low learning rates, and gives each output class exactly the same number of draws. Same27developmentholds; independent final remains unopened.

No currently evaluated candidate reaches the target. The next identified data route, Michael Tenoyo’s FretboardNet release, lists an unknown reuse license and lacks an established image-to-performer map. An exact permission/mapping request is awaiting the user’s approval before any external email is sent. No raw FretboardNet data has entered training.
