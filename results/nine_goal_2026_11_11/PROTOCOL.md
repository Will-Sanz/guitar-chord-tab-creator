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

## Independent evaluation and promotion

Do not open a new final test until development performance makes it useful. Declare final performers, exact crops/holds, balanced supports, labels, exclusions, frozen candidate hashes, and acceptance rules before classifier inference. Every admitted chord must have equal support; failures stay in the denominator. Previously exposed Fitchett/Stuart/Couch and all earlier scored sources cannot count as new final performers.

Exceeding 90% on a small test is an estimate with uncertainty, not a guarantee for every camera or performer. Report sample count, per-chord recall, performer scores and uncertainty. Check historical regressions and actual browser inference before updating production. If the candidate fails, keep the website model and continue development using explicitly exposed sources.
