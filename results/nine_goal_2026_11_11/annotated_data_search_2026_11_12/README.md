# Better annotation search — November 12, 2026

**Subsequent authorized experiment:** the user requested a small FreiHAND trial after this search. [512 training samples were acquired and tested](../freihand_pretrain_2026_11_12/README.md); both transfer and matched guitar-only control score4/27. The search-time no-acquisition statement below is historical. No website change.

**Found better-matched annotation leads, but no new guitar-specific training export was obtained or admitted.** No new fit, paid compute, accuracy claim, final-test opening or website change. This search does not establish that advertised labels are more precise than our existing labels. Machine-readable coverage, access checks and pinned repository revisions are in [screen.json](screen.json).

The immediate problem is precision, not just chord image count: the last refined detector located only 39/169 identified fingertips within a quarter of local string spacing on reused validation photos. Its all-nine pipeline scored 5/27, below the website's 15/27. New sources must supply camera-space localization supervision, not just folder names or symbolic fingerings.

## Ranked options

| Source | Relevant supervision | Practical finding |
|---|---|---|
| [Tasneemdzk Guitar Chord Fingertips](https://universe.roboflow.com/tasneemdzk/guitar-chord-fingertips) | Keypoint dataset, 1,749 images, CC BY 4.0 | Strongest new guitar fingertip lead. Listed classes A/B/C/D/E/F/G omit Am/Em/Dm. Actual point schema, labeling method, precision and person IDs remain unverified; no anonymous export obtained. |
| [guitar-fret-6pt](https://universe.roboflow.com/s-workspace-y3mjn/guitar-fret-6pt/dataset/1) | 926 images, fret/nut keypoints, CC BY 4.0 | Previously screened source, rechecked rather than newly acquired. Public version lists 710/144/72 split. Its download page visibly opens “Login or create a free account.” No login attempted. |
| [FreiHAND official release](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html) | 21 annotated 3D joints, RGB, camera intrinsics, segmentation | Best documented direct-download generic-hand fallback. 32,560 distinct training samples, four processed variants each; 3.7 GB archive. Research-only/noncommercial with citation. No guitar, board, contact or chord labels, so transfer to our task is unproven. No bulk download or fit. |
| [GuiFiR official release](https://github.com/kmu-ee-ailab/guifir_dataset) | Guitar tablature/boxes; strong pose labels in validation/test | Upstream still lists no strong pose GT for the 900 training clips/29,051 frames. No separate Synth training download found in checked repository. Existing local audit retained; official 543 validation and 2,048 test pose frames stay reserved. |
| [MMIP](https://mmip.cs.ucy.ac.cy/) | Synchronized finger/instrument motion capture and multiangle guitar video | Relevant later lead, but portal timed out and RGB projection/calibration, reuse terms and nine-chord coverage are unverified. [Cited Zenodo record](https://zenodo.org/records/15830081) contains its paper, not the training archive. |

The six-intersections-per-wire description for guitar-fret-6pt is corroborated by an [independent export audit](https://github.com/pgil256/tab_vision/blob/c2f4832b558386f16e62225e780fb1f0c91f1d99/LICENSES.md), not our inspection of raw annotations. It should complement finger labels; it does not itself identify pressing fingers or all nine chords.

Also screened: Wang/Ohya's [2018 guitar pose paper](https://doi.org/10.2352/ISSN.2470-1173.2018.09.IRIACV-204) describes RGB/depth scenes and expert 16-joint annotation, but no usable release endpoint/license was established; its pose experiment uses 524 images, not the whole approximately 8,000-image collection. Robot physical-augmentation recordings do not establish human fingertip GT. The 32.5 GB electric-guitar multimodal archive likewise lacks a verified usable camera-space fingertip schema in this review. Audio-only and symbolic-fingering datasets do not solve the localization task.

## Admission and next experiment

The best task-matched combination is fingertip points plus identified string/fret intersections. A major-chord localization set could help minors too, but that must be measured across **G C D A E Em Am Dm F**, not inferred from a seven-class page. These are candidates, not a verified all-nine training solution.

Before fitting: obtain an authorized export or public mirror, check actual point identities/visibility and original-image coordinate scaling, review precision at string scale, audit overlaps against existing training/development images, and group complete performers/captures across splits. Preserve minors and all failures in evaluation. Cap a first comparison to a small sample and one local fit; use the old detector as a control and select on training-side validation. Do not spend on a broad architecture sweep or replace exact labels with our own predictions while calling them ground truth.

Under the standing no-Roboflow constraint, the directly accessible fallback is generic FreiHAND pretraining, not newly verified guitar-specific supervision. It is lower priority than task-matched annotations and was deferred to avoid a speculative multi-gigabyte acquisition/training run. No author outreach or account request was made. Do not move GuiFiR validation/test into training to work around access limits.

The website remains unchanged. These are research findings, not improved accuracy. Source metadata/JSON and relative documentation links were checked; no model/browser regression suite was rerun because inference and website files did not change.
