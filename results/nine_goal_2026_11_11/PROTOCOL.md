# Nine-chord improvement, ongoing

Target: strictly greater than 90% balanced accuracy for G, C, D, A, E, Em, Am, Dm, F on previously unscored performers, followed by website promotion only after regression and browser parity checks. No success is claimed yet.

## Data and attribution

Additional photographs: 33 native F image groups from the training split of [dduka/guitar-chords](https://huggingface.co/datasets/dduka/guitar-chords), pinned revision `4781653699f22293e7ee6109871565595737b1a5`. All groups appearing in published valid/test partitions are blocked. One augmented file per remaining original stem is admitted; raw images stay local. Downloader verifies source-provided SHA-256 identities. The consolidated dataset card attributes these primary sources:

- school-sps5k, [ChordDetection 2.2](https://universe.roboflow.com/school-sps5k/chorddetection2.2), CC BY 4.0.
- school-sps5k, [ChordDetection v11](https://universe.roboflow.com/school-sps5k/chorddetection/dataset/11), CC BY 4.0.
- guztiart, [Chord Gitar Detection](https://universe.roboflow.com/guztiart/chord-gitar-detection), Public Domain.

The mirror does not map every file to an individual upstream project. Admission relies on its explicit provenance for these original `.rf.` F files, not an assumption that public GitHub/Hugging Face visibility grants a license. Additional later frame collections without established provenance are excluded. Person identities in public photographs remain unresolved.

Existing training fields retain their previous provenance and restrictions; this is an openly reusable **addition**, not a claim that all legacy project training data has a verified open license. See preceding experiment manifests. Released evaluation clips remain evaluation/development evidence and are not redistributed.

## Development selection

ConvNeXt Tiny, official torchvision ImageNet weights (SHA-256 `983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d`), replaces MobileNet for an experiment only. Ten outputs include unknown. Existing training fields plus new F photos: 2,654 fields, 144 F fields. Every output class has equal expected sampling mass, with corpus/person/group balancing inside each class.

24 epochs: two head-only, then 22 whole-network. Exact settings/code/data hashes recorded before fitting. Select the highest 27-hold balanced development accuracy, breaking ties by lower frame cross entropy. Three known performers each supply one five-frame hold per chord; all three were exposed in preceding work. They are validation only, never a fresh test or an independent 90% claim. No fields from these performers enter this fit. Pixel overlap is checked, but this does not resolve anonymous photograph identities or near duplicates.

Local GPU, no paid cloud resource. Hold averaging and 0.4 unknown cutoff match the existing experiment; website sequential behavior still needs separate verification before any release.

### Development update: licensed performers

The first run stopped after eight completed epochs (declared maximum 24), with best development 11/27 at epoch four and no subsequent improvement. Its recorded code is Git commit `224c930`; full history, predictions, stop reason and selected weight hash are retained under `convnext/`. It is rejected for website promotion. No independent final test was opened.

Added 260 fields from 26 holds across **five new licensed performers**: Andy Guitar, Sound Guitar Lessons With Jared, Yourguitarguide, YBPlaysMusic and Jacob Lamb. Each source's metadata explicitly reports `Creative Commons Attribution license (reuse allowed)`. Exact source titles, attribution URLs, channel identities, hashes, sampling times, crops and transformations are in `licensed_expanded_sources.json`; license verification is source-specific. This addition supplies all nine target chords; the native counts differ, while expected training weight remains equal per output class. Camera cuts, incomplete finger placement, and a falsely proposed Dm practice segment were rejected during source/crop review. Diagrams and chord names are excluded from training crops. Labels remain AI-reviewed teacher demonstration labels, not independent expert ground truth.

The expanded-data fit (`convnext_teachers/`) starts from the first run's best checkpoint, trains all layers for a maximum 16 epochs, backbone learning rate 7.5e-5 and classifier 3e-4, with rotations up to 25 degrees. It uses 2,914 training fields; the same exposed 27 development holds stay out of fitting. Its exact declaration precedes training, and development scores are not independent accuracy claims. All weights remain local pending a successful independent evaluation. No paid compute used.

### Camera normalization comparison

`nine_goal_align.py` applies the existing RTMPose hand estimator and `align_hand` affine transform to normalize hand scale and orientation without consulting chord labels. Missing/degenerate pose falls back to the original field; no evaluation fields leave the denominator. Of 2,914 training and 135 development fields, 2,737 and 135 were aligned, respectively. Source pixels remain the cached 224-resolution inputs; enlargement does not restore detail. The exact cache hash and source/code identity are in `alignment.json`. Original versus transformed examples were visually inspected before classifier scoring.

Frozen DINOv2 on canonical inputs reaches only 4/27 development holds and is rejected. The unaligned frozen DINOv2 (2/27) and estimated-pose classifier (9/27) are also rejected, with full variant scores/predictions retained. Both use all 27 development units, including missing detections as unknown failures.

A further ConvNeXt comparison (`--aligned`, `convnext_aligned/`) may start **only after the expanded run freezes**. It uses that run's best checkpoint, unchanged training/validation membership, eight full-network epochs, backbone 7.5e-5 and classifier 3e-4, rotations up to 12 degrees, and the same development-only selection rule. This isolates the preprocessing change from adding more examples. No fresh final test or website promotion is authorized by a development score alone.

## Independent evaluation and promotion

Do not open a new final test until development performance makes it useful. Declare final performers, exact crops/holds, balanced supports, labels, exclusions, frozen candidate hashes, and acceptance rules before classifier inference. Every admitted chord must have equal support; failures stay in the denominator. Previously exposed Fitchett/Stuart/Couch and all earlier scored sources cannot count as new final performers.

Exceeding 90% on a small test is an estimate with uncertainty, not a guarantee for every camera or performer. Report sample count, per-chord recall, performer scores and uncertainty. Check historical regressions and actual browser inference before updating production. If the candidate fails, keep the website model and continue development using explicitly exposed sources.
