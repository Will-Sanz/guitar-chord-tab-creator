# Finger / fretboard geometry results — November 8–9, 2026

The new geometry model improves C on the existing tutorial comparison, but it **does not meet the requested accuracy or G/D preservation requirements**. It remains an experimental prototype; application defaults, old checkpoints, demo and slides are unchanged. Reliable physical finger-to-string/fret contact mapping has **not** been demonstrated.

## Main comparison: same existing footage

Final candidate was chosen from validation only, before inspecting these scores. All unknowns and missing detections remain in the denominator. These are reused development inputs, not a new blind person test.

| Input / unit | Model | C correct | G correct | D correct | Total |
|---|---|---:|---:|---:|---:|
| Jo / Megan: two-frame holds | Unchanged RGB reference | 1/10 | 9/10 | 10/10 | 20/30 |
| Jo / Megan: two-frame holds | New geometry model | 5/10 | 6/10 | 6/10 | 17/30 |
| Will: frames | Unchanged RGB reference | 0/13 | 11/13 | 14/14 | 25/40 |
| Will: frames | New geometry model | 0/13 | 7/13 | 1/14 | 8/40 |
| HF: photos | Unchanged RGB reference | 12/14 | 7/14 | 11/15 | 30/43 |
| HF: photos | New geometry model | 1/14 | 3/14 | 2/15 | 6/43 |

On tutorial holds, C improves **1/10 → 5/10**, but G drops **9/10 → 6/10** and D **10/10 → 6/10**. Will C remains **0/13**, with substantial G/D regressions. This fails the user’s preservation requirement and is not a deployment success. Tutorial frame scores are 37/60 versus RGB 39/60; averaging two frames with the frozen threshold gives 17/30 versus 20/30 holds. Missing geometry contributes unknown probability 1 when averaging; it is not omitted.

## What was actually trained

**RGB hand crop → U-Net marker locations → finger coordinates relative to string/fret references → small coordinate-only chord classifier.** No image embeddings or source IDs enter the chord classifier. The physical contact decoder is separate and refuses unverified or ambiguous contacts.

The trained target is four source finger markers, six ordered string reference points and a union map of visible fret references, plus marker availability. It is **not a 21-knuckle or pressure/contact model**. The available public annotations do not provide those labels. Availability means a usable source marker, not proof a finger is visible, lifted or pressing. Missing finger observations never become an open-string label.

Rotation (±15°), translation, scale and brightness augmentation transform markers with images. The assignment architecture and weights were reused read-only, including a comparison transferring anatomical tip filters 8/12/16/20. Full-data refinements balance web/Nikon localization losses. The pretrained spatial encoder and the final single-location objective were both trained and evaluated; all attempts are retained.

| Variant | Training originals | Validation finger F1 | Finger identities | Validation G/D guard |
|---|---:|---:|---|---|
| Anonymous U-Net 128 | 247 | 0.834 | Unordered | Not the named-head comparison |
| Anonymous U-Net 256 | 247 | 0.836 | Unordered | Not the named-head comparison |
| Named fingers, guitar init | 247 | 0.608 | Provisional named rows | Fail |
| Named fingers, assignment init | 247 | 0.656 | Provisional named rows | Fail |
| Named fingers, all 593 photos | 510 | 0.720 | Provisional named rows | Fail |
| Pretrained MobileNet U-Net | 510 | 0.469 | Provisional named rows | Fail |
| Single-position refinement (selected diagnostic) | 510 | 0.709 | Provisional named rows | Fail |

F1 is measured at 5 pixels in the 128px comparison frame; unordered and named-finger scores are different tasks. The 256px model’s stricter selection is documented in its protocol. It initially ran one batch-16 epoch, then restarted with microbatches of 4 / accumulation 16 before checkpoint selection; the interrupted trial is retained locally.

The final named candidate is the single-position refinement, selected epoch 5 of 10. It uses spatial cross-entropy for one-point channels, retains the fret-union loss, and refines the full-data U-Net. Its validation finger F1 is .709 versus .720 for the prior full-data model; its assisted chord macro F1 is better (.638 versus .620). Selection first requires the RGB validation G/D floors (G 2/9, D 8/9), then C recall and macro F1. **Every named candidate fails the guard**; the chosen one is only the strongest rejected diagnostic. The pretrained MobileNet U-Net finishes 20 epochs but reaches finger F1 .469 and assisted target accuracy 9/24, so a larger pretrained encoder did not solve localization.

## Component check: supplied markers versus detected markers

| Final model, 58 validation photos | C | G | D | Target correct | Other-chord rejection |
|---|---:|---:|---:|---:|---:|
| Annotated markers + annotated board | 6/6 | 9/9 | 9/9 | 24/24 | 25/34 |
| Detected markers + annotated board | 4/6 | 8/9 | 7/9 | 19/24 | 18/34 |
| Detected markers + detected references | 4/6 | 7/9 | 6/9 | 17/24 | 21/34 |

The 24/24 annotated-marker result shows that this small validation set contains useful coordinate information; it is an assisted diagnostic, not automatic accuracy or proof of physical contacts. Detection errors reduce performance even when the board references are supplied. Multiple validation-driven experiments also mean this is not independent confirmation.

## New photo holdout: precision is still insufficient

The frozen photo test has 25 photos from 11 conservatively grouped scenes: **only C 1, G 2, D 2**, plus 20 other chords. Unknown person identities prevent a person-disjoint claim. Do not generalize a five-target chord score into a deployment accuracy.

| Variant | Detected markers / annotated board: target correct | Detected markers / detected references: target correct | Strict finger hits / annotated markers |
|---|---:|---:|---:|
| Anonymous U-Net 128 | 4/5 | 2/5 | 21/63 |
| Anonymous U-Net 256 | 5/5 | 4/5 | 25/63 |
| Named fingers, guitar init | 3/5 | 2/5 | 19/63 |
| Named fingers, assignment init | 3/5 | 2/5 | 15/63 |
| Named fingers, all 593 photos | 3/5 | 3/5 | 21/63 |
| Pretrained MobileNet U-Net | 2/5 | 3/5 | 12/63 |
| Single-position refinement (selected diagnostic) | 3/5 | 3/5 | 18/63 |

The strict diagnostic uses one quarter of the annotated local string gap on the 19 photos with all six string references. The final model gets **18/63 identified finger markers (28.6% recall)** within that distance, despite coarse finger recall **64/77 (83.1%)**. It gets all six identified string references within the 3px tolerance on **18/19 photos**. This separates “near the finger” from the precision needed to choose a neighboring string. These are marker-localization metrics, not contact accuracy; lifted fingers and hidden pads remain unresolved.

The anonymous 256px pass improves strict localization from 21/63 to 25/63, but transfers poorly to the existing design footage. Its automatic photo condition still uses supplied string direction/order; it is not equivalent to independently identifying physical string names. The original assignment-initialized anonymous model is also retained: coarse photo finger F1 .871 versus .873 for random initialization, with strict hits 22/63 versus 21/63. No test result was used to change a model or threshold.

## First geometry test on existing footage

Thirty holds were selected before annotation: Tom 12, Hal 9 and Tony 9; ten per chord. The provisional AI visibility audit finds 19 low-detail views, 2 medium-detail zoom views and 9 bright closeups. Intended chord names and canonical shapes were never used to fill hidden contacts. The audit cannot supply verified physical press/contact ground truth, so the planned ≥80% observable-hold / ≥90% correct scorable-contact gate remains **unproven**, not passed. Public-marker training proceeded as a separate component diagnostic.

One closeup keyframe has provisional manual string centers at the nut and fret 3. Physical fret spacing is nonuniform. KLT/RANSAC board tracking accepts **7/8 transfers**, plus the reference frame (**8/9 total**); it rejects one G frame. Tracking residual measures internal fit, not independent grid accuracy. Missing calibration remains unknown.

| Variant: detected board references | C / 10 | G / 10 | D / 10 | Total / 30 |
|---|---:|---:|---:|---:|
| Anonymous U-Net 128 | 0/10 | 3/10 | 3/10 | 6/30 |
| Anonymous U-Net 256 | 0/10 | 1/10 | 2/10 | 3/30 |
| Named fingers, guitar init | 1/10 | 4/10 | 2/10 | 7/30 |
| Named fingers, assignment init | 2/10 | 4/10 | 4/10 | 10/30 |
| Named fingers, all 593 photos | 3/10 | 3/10 | 2/10 | 8/30 |
| Pretrained MobileNet U-Net | 0/10 | 6/10 | 1/10 | 7/30 |
| Single-position refinement (selected diagnostic) | 5/10 | 4/10 | 2/10 | 11/30 |

The old RGB model gets 30/30 on these design frames, but it trained on those instructors; this is not its external test. New point/head models did not train on those tutorial frames. With transferred manual calibration, the final model gets **6/9 closeup chords** (C 3/3, G 2/3, D 1/3), including the failed track as unknown. In the full 30-frame denominator, the remaining uncalibrated views stay unknown.

In the fixed C keyframe (index 12), the semantic head guesses C, while all three detected finger markers produce ambiguous physical cells. Index spans D/G/B at fret 1; middle spans A/D at frets 2/3; ring spans low E/A at fret 3. All have `contact_verified=false`. The six-pixel candidate radius is a declared heuristic (four pixels marker uncertainty plus two calibration pixels), not a statistical confidence interval. A correct chord label does not establish a correct contact map. A local overlay is saved at `scratch/finger_fret_20261108/geometry_final_example.png`; copyrighted tutorial media is not redistributed in Git.

## Data and source audit

The public geometry source is [LincLabUCCS/Albert, pinned revision 5d4a447](https://github.com/LincLabUCCS/Albert/tree/5d4a447eda666c6010b0ecee5f49416d1ea910f2), associated with [AlbertMitjans/chord-detection](https://github.com/AlbertMitjans/chord-detection). It supplies 180 web photos, 208 Nikon photos and 205 second-angle Nikon photos: **593 originals**, not 4,000 augmented copies. The full split is **510 train / 58 validation / 25 test**. Forty-two training photos lack source chord labels and supervise localization only. The chord head uses usable, source-labeled training coordinate records; it does not invent labels for the 42 missing entries.

All original 330 image arrays, points, masks and split records are unchanged. All 263 added originals are training-only. Supplemental exact-crop and held-out difference-hash-neighbor checks find no exclusions. All Nikon photos stay in one unresolved training family; web scenes use conservative manual/perceptual groups. This does not prove person independence or remove all near-duplicate risk. Pinned manifests include file sizes, Git blobs and SHA-256 checksums.

Nikon annotation coordinates are relative to the supplied hand crop, which is respected. Source finger rows are provisionally interpreted as index/middle/ring/little from 12 reviewed photos: **10 training and 2 validation**. The initial “12 training” wording was corrected with unchanged tensor digests; no formal source dictionary or human verification is claimed. String-row identities are also provisional. Source fret references lack trusted absolute numbering, so the semantic classifier uses normalized spacing; physical numbered calibration is separate.

[The supplied Hugging Face dataset](https://huggingface.co/datasets/dduka/guitar-chords) and the earlier Keck images provide chord labels, not dense joint/contact/grid labels; earlier experiments retain them, and the old HF evaluation remains a reused diagnostic. Symbolic fingering datasets are not image ground truth. GuiFiR official validation/test and the MB instructor reserve remain unused. Public research data is not automatically open licensed: the Albert repository has no explicit dataset license and contains web imagery, so raw photos/CSVs stay local and are not rehosted.

## Runtime and checks

| Variant | Median processing, ms | p95 processing, ms |
|---|---:|---:|
| Anonymous U-Net 128 | 24.2 | 38.9 |
| Anonymous U-Net 256 | 62.0 | 76.9 |
| Named fingers, guitar init | 21.7 | 28.3 |
| Named fingers, assignment init | 22.8 | 41.3 |
| Named fingers, all 593 photos | 21.3 | 27.5 |
| Pretrained MobileNet U-Net | 49.4 | 57.3 |
| Single-position refinement (selected diagnostic) | 21.4 | 26.2 |

Final processing is **21.4 ms median / 26.2 ms p95**, 100 warmed-up decisions after ten warmups, four CPU threads on macOS arm64. It includes grayscale conversion, board tracking/RANSAC, ROI preparation, point inference, decoding and physical candidate mapping. It excludes video/camera capture, hand detection, calibration startup and temporal smoothing. This is not a measured live capture-to-decision or chord-change response. Accuracy is the current blocker. Timings are single-run local measurements, not a cross-device benchmark.

Validation: 100 runtime tests pass with 15 optional Torch tests skipped in the runtime environment; 18 geometry/Torch tests and 30 existing training regression tests pass in the Torch environment. Historical supervised, TA and transformer evidence rechecks pass. The independent standard-library [recheck](recheck.py) recounts every public-photo, design-frame and reused-development classification score, including unknowns and two-frame hold averaging, and verifies selected model hashes. Data-integrity checks confirm frozen inputs; the assignment inventory shows **25,221 files unchanged**, with all six critical hashes matching. No assignment notebook was executed and no environment packages were installed.

## What should happen next

Keep this prototype for diagnostics and retain the current application behavior. The next model needs verified guitar-specific **finger-joint and contact/visibility labels**, with held-out people and cameras, rather than another architecture change on these sparse marker targets. Annotate visible knuckles and finger chains to help infer identity, but supervise pads/contact separately; a knuckle projected onto the board is not a press. Start with a camera view that resolves the relevant strings and contacts, then confirm the observability gate. Use uncertainty/unknown for hidden evidence. Only after reliable localization should a learned geometry/graph or temporal model replace the current recognizer. No architecture can recover unseen contact ground truth from a single ambiguous frame.

[Reproduction instructions](REPRODUCE.md) · [Frozen selection](final_selection.json) · [Input integrity](data_integrity.json) · [Original plan](../../FINGER_FRETBOARD_PLAN.md)

AI disclosure: Codex acquired and audited sources, provisionally reviewed imagery/calibration and marker-row meanings, implemented and trained these prototypes, computed/rechecked results and wrote this report. No subagents were used in this geometry run. A guitarist has not independently verified the contact references or anatomical row interpretation.
