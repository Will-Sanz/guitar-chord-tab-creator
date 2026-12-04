# Full nine-chord test

This protocol was written before viewing model outputs on these recordings. The primary result is the number of correct chord holds divided by all 54 holds. Success at the 75% target requires at least **41 correct out of 54**. Each of three new performers supplies two separately formed examples of G, C, D, A, E, Em, Am, Dm and F. Unknown predictions count as errors. Also report results for every performer and chord.

Use the previously reserved lesson sources in order: Paul Burke, Jim Snedeker Music and NF studio. Check uploader/channel, visual identity, chord coverage and independence against the known source inventory. For each chord use the earliest two clearly labeled, visually sustained demonstrations, separated by a visible release or different chord, or in different recordings. A strum or alternate view of the same uninterrupted hand shape does not count as a second performance. Seek another identifiable recording from the same performer when a lesson contains one clear demonstration. Replace an insufficient performer only for a documented eligibility failure before inference.

Use five equally spaced frames from the stable portion of each hold. Fix a single diagram-free fretting-hand crop per camera shot independently of class or predictions. Record the source timestamp and original uncropped frame dimensions so the same selection can be replayed. Exclude examples where labels, diagrams or the strumming hand contaminate the classifier input. The reported task is chord recognition on a hand crop. State how the crop was obtained. An end-to-end localization claim requires a separate full-frame evaluation.

Freeze all 54 labels, source identifiers, timestamps, crop coordinates and image hashes before scoring. Fix the candidate checkpoint and inference procedure using training and development sets. Score the deployed model and one candidate together. Save their complete predictions. All results from a scored test are exposed for subsequent work. A nine-chord result does not establish accuracy for a newly expanded vocabulary.

Keep teaching footage and extracted frames in the private study workspace. The distributable record contains citations, sampling details, checksums and results. Record limitations from any unidentified people in the website model's historical photo corpus.

## Ten-chord supplement

Also collect six independent B minor holds, two per performer. Prefer the same three guitarists. Use a different identified reserve player for a B minor slot only if no verifiable B minor lesson by the original performer contains two separate demonstrations. Record any substitution before model scoring. Report the original 54-hold result and the ten-chord 60-hold result, with 45/60 required for the expanded 75% target. Compare models using their actual output vocabularies and count unrecognized B minor examples in the expanded denominator.
