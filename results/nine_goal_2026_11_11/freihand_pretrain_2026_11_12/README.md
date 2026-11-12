# Small FreiHAND transfer trial — November 12, 2026

**Completed; no nine-chord improvement and no website promotion.** FreiHAND and its matched additional-guitar-training control both score **4/27 holds (14.8%)** on the existing exposed development set, exactly three holds per chord. The website control is 15/27; the preceding joint detector scored 5/27. No fresh performer test was opened.

## Actual training and cost

Both arms start from the same frozen, previously guitar-trained two-stage detector, checkpoint `2b456cbec2f9afe031a10d1e0065675f3d6fedb6dab8ab1e6808f903f5f034a5`. This is a small warm-start transfer experiment, not training a new network from scratch.

- **Control:** three epochs on guitar localization, then two more guitar epochs.
- **FreiHAND:** three epochs on 512 distinct FreiHAND training samples, then the same two guitar epochs.

Each arm has five epochs and 320 optimizer steps. Guitar data remain 510 training photographs; existing 58-photo validation only calibrates decoding thresholds after fixed final epoch five. No checkpoint is selected on nine-chord development. Both arms use identical optimizer settings and seed. Combined local training takes **135.9 seconds**, under the 600-second cap; paid compute is zero. MPS has a nondeterministic scatter backward operation, recorded as warn-only; numerical inference replay is verified separately.

The [official FreiHAND release](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html) supplies 3D joints and camera intrinsics. We project index/middle/ring/little tips 8/12/16/20 using the [official projection convention](https://github.com/lmb-freiburg/freihand/blob/master/utils/fh_utils.py), then transform to 128px inputs. All 2,048 projected tips are in frame. We do **not** invent visibility, contact, fret or string labels. Generic samples supervise only the four tip maps; guitar samples retain all marker supervision. Seeded horizontal reflection on half the generic augmentations avoids assuming a single hand orientation. Eight sample overlays were visually reviewed before fitting.

Only one `auto` background variant is used per original training ID; no official evaluation samples. Eight deterministic windows are chosen by archive storage order, without looking at chord outcomes. Eight windows do not establish eight performers. The first ID-spaced retrieval hit its 160 MiB cap because the ZIP's image order is scattered; it saved no training data or model. The revised subset downloads **90 MiB** within a 96 MiB retry cap, with cumulative attempted transfer bounded by 256 MiB. The full 3.7 GB archive was not downloaded. ZIP CRCs, per-image hashes, source annotation hashes and resulting cache hashes are recorded. Raw data and weights remain local under research-only/noncommercial source terms; cite Zimmermann et al., ICCV 2019.

## Results and limitations

| Existing exposed photo-validation measure | Guitar-only control | FreiHAND transfer |
|---|---:|---:|
| Finger F1, 5px tolerance | .714 | .713 |
| String F1, 3px tolerance | .856 | .860 |
| Fret F1, 3px tolerance | .911 | .906 |
| Identified fingertip hits within quarter-string spacing | 36/169 | 49/169 |
| Strict fingertip precision / recall | 20.3% / 21.3% | 24.4% / 29.0% |
| Balanced nine-chord development holds | 4/27 | 4/27 |

The stricter localization diagnostic improves, but coarse finger F1 does not. Strict counts use the same 53 validation photos with all six annotated strings; they are not chord accuracy, measured contacts or independent confirmation. Generic anatomical tips also differ from the guitar source's provisional marker convention. This small trial does not establish that larger or different FreiHAND pretraining cannot help; it does not justify more compute or deployment now.

Both chord heads select 441D cached joints plus 62D detected-marker features, gamma 1 / ridge 1, using the same six-known-creator training folds. Class/corpus/capture weighting and cutoff .4 are unchanged. All 135 development frames and 27 holds remain, including unknowns/missing references. Per-chord correct counts are identical, each out of three: **G2, C0, D0, A0, E0, Em1, Am0, Dm1, F0**. No labels or evaluation memberships were changed. Anonymous localization-photo people remain unresolved, so this is not a globally person-disjoint accuracy estimate.

## Verification and reproduction

`freihand_subset.py` retrieves the bounded subset; `freihand_pretrain.py train` runs the two arms and `evaluate` freezes both training-side head selections before scoring development labels. `verify_freihand_pretrain.py` restricted-loads checkpoints, checks hashes, recomputes all 135 probabilities per arm and repeats the photo diagnostics. Four-frame CPU/MPS heatmap errors are at most **6.62e-6**. Five focused tests pass, covering projection, bounded ZIP access, missing guitar supervision and trainable identity-preserving refinement. JSON, code syntax and staged-file checks pass.

Website files and inference assets are unchanged; browser tests were not rerun. `decision.json` rejects promotion. All model checkpoints, source images and feature arrays are ignored; GitHub stores protocol, hashes, selection records and predictions.
