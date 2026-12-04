# Independent confirmation set for ten guitar chords

Three additional guitarists each demonstrate G, C, D, A, E, Em, Am, Dm, F and Bm. Each performer contributes ten held shapes, giving 30 scored decisions. A result of 23/30 reaches the 75% target. Every teacher covers all ten classes. The five frames from each hold support one decision. The original nine-chord subset has 27 holds and requires 21 correct to reach 75%.

The selected source-balanced classifier and the deployed website each recognized **12/30 performances (40.0%)**. Each recognized **12/27** on the original nine chords and **0/3** on B minor. The descriptive 95% Wilson interval for each 12/30 result is 24.6%–57.7%. The sample contains only three performers. The registered release threshold was 23/30. [Decision](decision.json) · [Candidate predictions](source-balanced-head-score.json) · [Website predictions](website-baseline-score.json) · [Independent reproduction of every hold](reproduction.json)

| Guitarist | Website | Source-balanced classifier |
| --- | ---: | ---: |
| Michael Hernandez | 4/10 | 2/10 |
| Richard Herrejón | 5/10 | 6/10 |
| Piku Attri | 3/10 | 4/10 |

The new classifier recognized E minor from all three guitarists, compared with one for the website. It missed all G, F, D minor and B minor examples. The first experiment tested a different ten-chord classifier and produced 15/60 against 18/60 for the website on a different cohort. [First full test](../award_test_2026_12_03/) · [Colab training](../award_followup_2026_12_03/) · [Explore the individual calls](https://guitar-chord-tab-creator.vercel.app/research.html#confirmation)

| Instructor | Source recordings | Label evidence |
| --- | --- | --- |
| Michael Hernandez | [Major and minor chords](https://www.youtube.com/watch?v=zT7Rak_cHgY) | The teacher plays a major-chord sequence followed by a minor sequence. Each chosen segment displays the chord name and diagram. |
| Richard Herrejón | [Major chords](https://www.youtube.com/watch?v=UzvuN6oeY_U) and [minor chords](https://www.youtube.com/watch?v=dJU9Hp-B6aY) | The major lesson displays chord diagrams. The minor lesson names each shape in Spanish and shows the corresponding diagram. |
| Piku Attri | [Basic chords, part 1](https://www.youtube.com/watch?v=rTMN8rCBWkw) and [part 2](https://www.youtube.com/watch?v=PsLekyPMBqY) | A close-up shows the left hand and the accompanying chord diagrams. The B minor example uses the four highest strings, with F♯ in the bass. |

These courses contain one systematic teaching pass covering every target per performer. We registered one hold for every class before selecting timestamps. The courses vary in how often later demonstrations and recaps repeat individual chords. We used the teaching labels to annotate the original footage, visually checked each hold at its boundaries, and excluded written cues and diagrams from the four fixed camera regions. The input represents a website user who has already framed the fretting hand. This study measures ten-way recognition on known chord demonstrations. Chord-boundary detection, open-world rejection and automatic hand localization require separate evaluations.

The comparison pool included 2,281 training images, 192 validation images, 135 historical images, the 300 frames from the first 60-hold test and 20 supplemental development frames. It contains every input from the older 1,381-frame Colab package. There were no known recording or performer ID intersections. The exact, reflected and perceptual comparisons covered 439,200 image pairs in each orientation. No pair met the duplication screen. Visual review of 31 nearest candidate pairs also found distinct captures. The two third-party training image collections contain unidentified contributors, which prevents a complete person-by-person audit. These three instructors also limit estimates of performance across guitarists. Report individual instructor counts alongside the pooled score. [Overlap review](overlap_review.json)

The sources listed above did not declare a reusable media license in the retrieved metadata. The private evaluation workspace contains the raw videos and model inputs. This directory contains the protocol, source references, annotation times, reconstruction code and integrity hashes. The set was unscored when frozen. [Preregistered design](protocol.md) · [Manifest](manifest.json) · [Freeze receipt](freeze.json) · [Preparation script](prepare.py)
