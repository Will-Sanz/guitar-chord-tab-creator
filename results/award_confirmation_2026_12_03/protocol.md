# Independent ten-chord confirmation

Registered December 3, 2026, before timestamp selection, decoding of source video files for exact holds, inference, or use for training. The source catalog and uniformly spaced, unlabelled-in-time previews were used only to establish chord coverage, camera suitability, and the availability of distinct demonstrations.

## Cohort and units

Reserve all five named teaching recordings and all three performers, including all their other recordings, from training, checkpoint selection, calibration, development and demonstration. The test contains one physical hold per performer per chord: 3 × 10 = 30 independent scored holds. Each chord has three votes and each performer ten. The three courses teach each chord in a single labelled main walkthrough. Some contain recaps or repeated strums; a second visibly released-and-reformed hold is not established for every performer and chord. Do not count recaps, repeated strums, nearby frames or added recordings as extra trials.

| Performer | Source channel ID | Official teach-through recordings reserved |
| --- | --- | --- |
| Michael Hernandez | UCg3Z08idemId6vMEODhA8Bg | zT7Rak_cHgY, basic major and minor chords |
| Richard Herrejón | UCeH_D2ygm8b1jm1lLbEbDzg | UzvuN6oeY_U, majors; dJU9Hp-B6aY, minors |
| Piku Attri | UCZviKjIaKxi-qDfyRpcD_2w | rTMN8rCBWkw, part 1; PsLekyPMBqY, part 2 |

Fixed labels are G, C, D, A, E, Em, Am, Dm, F and Bm. For Richard's Spanish labels, Do, Re, Mi, Fa, Sol, La, Si map to C, D, E, F, G, A, B, and menor indicates minor. For Piku, part 1 supplies A, Am, C, E, Em, and part 2 supplies D, Dm, F, G, Bm. Michael's song attributions and other incidental performances are ineligible.

## Annotation, crop and independence rules

Use the first dedicated main lesson segment explicitly labelled by the instructor, without looking at any model output. Within that segment choose a first clearly settled, fully formed demonstration with five usable frames spanning 0.48 seconds. The instructor must actually fret the labelled shape. Exclude transitions, instructions with an unfinished finger arrangement, still diagrams, titles, unrelated voicings during speech, and recaps. Use the earliest clearly suitable sampled hold in the lesson review; record the exact center and the supporting label in the manifest. A missing or uncertain cell remains missing and must be reported. Never replace a player, source, or hold in response to a prediction.

Use a source-fixed normalized hand-and-neck rectangle per published shot, set from its geometry before inference. Only amend geometry before scoring and document the shot if another camera position requires a different rectangle. Keep frets and all required fingers. Exclude chord diagrams, captions, written labels, watermarks, and any instrument graphics carrying labels. During review use the original frames for labelling and only the crop for the classifier. Follow the site's current uint8 RGB hand-crop + letterbox input. Pick frames at center ±0.24 s, ±0.12 s, and center. They form one hold. Lock all source IDs, crop rectangles, exact sample times, and pixel digests before a single selected model is evaluated.

Compare source, channel and named identity against the full available training/development inventories and the first 60-test list. Screen actual cropped pixels for exact duplication, perceptual near-duplication, and mirrored matches across these pools. Anonymous older image collections have incomplete identity provenance; report this explicitly. Keep third-party pixels private. Publish only links, source credits, reproducible annotation metadata and hashes.

## Primary result

Pool the five frame probability vectors for each hold using the already deployed aggregation pipeline fixed before any confirmation results, and count one correct top-label vote per hold. Report correct / 30, with 75% requiring at least 23 / 30, all three player denominators, all ten class denominators, and an interval explicitly conditional on this small cohort. Also report the nine-original-chord subset, with all ten prediction labels competing. A 75% result on the 27-hold subset requires 21 correct. Predictions outside the target chord count as wrong. Report the held-out study and its provenance separately from the original 60 and any previous scores. Choosing a model using this confirmation set converts it into development evidence and requires fresh confirmation.
