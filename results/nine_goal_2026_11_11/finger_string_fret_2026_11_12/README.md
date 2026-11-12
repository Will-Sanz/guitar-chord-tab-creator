# Joint finger, string and fret detection experiment

**Completed and rejected for website promotion.** Twelve epochs took 361 seconds locally, plus the interrupted first attempt. Best epoch four improves photo marker localization but both old/new nine-chord pipelines score **5/27 (18.5%)**, below the website control **15/27** and earlier research candidate **17/27**. No fresh final test or website changes.

| Existing photo validation metric | Old detector | Refined detector |
|---|---:|---:|
| Finger F1, 5px tolerance | .709 | .741 |
| String F1, 3px tolerance | .859 | .873 |
| Fret F1, 3px tolerance | .911 | .914 |
| Correct identified fingertips within quarter of local string gap | 26/169 | 39/169 |

Strict fingertip recall improves from 15.4% to 23.1%, still far below dependable string assignment. That diagnostic uses 53 of the 58 validation photos with all six annotated strings; it is not a chord score or verified contact accuracy. All 27 chord holds remain in the separate nine-chord denominator. Both classifiers select hybrid441D+62D, gamma1/ridge1 using training-side held-creator folds. Per-chord correct counts, out of three each, are identical: G2, C0, D1, A0, E0, Em1, Am0, Dm1, F0.

A usable relative-reference descriptor is recovered for 95/135 old versus 105/135 new development frames, but availability is not correctness. This supports the diagnosis that localization/transfer precision remains insufficient; it does not prove the only possible cause. Further broad classifier sweeps are not justified. A future localization experiment should address string-scale precision and closeup-video transfer with reusable annotations before another chord fit.

Verification passed: safe hash-checked checkpoint reload, all 135 frame probabilities recomputed for each head, four-photo CPU/MPS heatmap maximum error 1.30e-5. Twenty focused tests pass. No browser tests run because website source/model are unchanged.

This is our own compact two-stage detector, inspired by the joint spatial tasks in [Albert Mitjans' project](https://github.com/AlbertMitjans/chord-detection), not a reproduction of its hourglass architecture. Its published checkpoint was inaccessible in the preceding research. We reuse the earlier spatial U-Net as the first stage; a new small hourglass takes image features plus predicted finger/string/fret heatmaps and refines all eleven marker channels and ten availability scores. Zero-initialized corrections preserve the control exactly before training. Both stages receive supervision; no chord labels enter localization training.

Training reuses 510 annotated Albert photographs and the existing exposed 58-photo validation set. The 25-photo test partition is not read for inference or selection. Selection maximizes mean finger/string/fret validation F1; missing markers are not invented contacts. Source identities/order are provisional; no pressure, lifted-finger or verified pad-contact labels exist. Dataset redistribution terms remain unresolved: raw images and model weights stay local. Pinned source and tensor hashes are in protocol.json.

Budget: twelve epochs maximum and ten minutes local training overall, no paid cloud job or dependencies added. An initial 22.6-second attempt failed before its first optimizer step because strict deterministic scatter backward is unsupported on MPS. That declaration and failure receipt are preserved. Retry uses the same seed/data/architecture, warns for nondeterministic operations and reduces the remaining cap to 540 seconds. Numerical replay checks are required; exact training reproducibility is not guaranteed.

The same nine-chord procedure compares the old detector and new detector: decoded relative geometry, soft marker coordinates/confidences and missing-reference flag form 62 features. Optionally concatenate the existing frozen 441D joints. Whole-known-creator training folds select marker-only versus hybrid and RBF gamma .25/1, ridge 1. Both selections are frozen before scoring any development labels. All 27 exposed holds remain, exactly three per chord, including missing/unknown outcomes. The 477 classifier training fields represent 48 holds and six creators; anonymous localization-photo people prevent a global person-disjoint guarantee. No development examples or audio are used to train the detectors or classifier heads.

Run `finger_string_fret_experiment.py train`, then `evaluate`, in the existing model environment. First-run guards preserve completed artifacts. `verify_finger_string_fret.py` checks checkpoint hashes, safely reloads tensors, recomputes every development probability and compares CPU/GPU localization outputs. The website stays unchanged unless an improving candidate also passes localization, fresh-performer, historical regression, reuse and browser checks. Development accuracy alone does not satisfy the >90% goal.
