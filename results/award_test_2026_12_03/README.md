# Independent nine- and ten-chord evaluation set

The website recognized **18/60 (30%)** on this set. Its result on the original nine chords was **18/54**. The selected ten-chord MobileNetV2 recognized **15/60 (25%)**, including **13/54** on the original nine and **2/6** on B minor. It needed 45/60 to qualify. All 60 decisions for each model reproduced on a second machine from the original weights. [Website predictions](website-baseline-score.json) · [Candidate predictions](guitar-warm-start-score.json) · [Release decision](release-decision.json) · [Reproduction](reproduction.json)

Each of three new guitar instructors performs every target chord twice. The core benchmark covers 54 separately formed holds across G, C, D, A, E, Em, Am, Dm and F. Adding six B minor performances gives 60 holds across ten chords. Every chord has six examples. The 75% target requires 41/54 on the core benchmark and 45/60 on the expanded benchmark.

The nine recordings include a wide view, a close-up, annotated lessons and played progressions. We used the teachers' spoken chord names, the original diagrams or in-video labels, and the changing fingering to identify each hold. The five frames per hold span 0.48 seconds. We cropped the fretting hand with fixed camera-specific coordinates and removed the instructional graphics before resizing. The ground-truth labels and camera crops were fixed independently of model predictions. This evaluates recognition after a user or reviewer selects the hand region.

| Instructor | Core holds | Additional Bm holds | Evidence of independent formations |
| --- | ---: | ---: | --- |
| Paul Burke | 18 | 2 | He plays the nine chords in order, then announces and performs a second complete pass. A separate lesson demonstrates two B minor fingerings. |
| Jim Snedeker Music | 18 | 2 | Clearly named chord demonstrations recur in different played sequences. His progression lesson forms B minor in the key of D, moves through other chords, then returns to it. |
| NF studio | 18 | 2 | The teacher releases and reforms chords and plays additional examples in other lessons. We used an open D minor, an open E and a B minor barre from separately recorded demonstrations. |

The three channel IDs and nine original recording IDs are absent from the known source inventory. NF studio often frames only the fretting hand, so its public teaching channel, hand appearance and ring are the performer identity evidence. The original deployed model used some anonymous historical photos. Their unknown provenance limits the strength of any identity-separation claim about that model. All results describe these three performers and these particular recording conditions.

We checked all 300 test images against the 2,608 images in the expanded training package, including its validation and historical splits. Across 782,400 pairs in each orientation we found zero identical images, zero perceptual-hash flags and zero local-feature geometry flags. Visual inspection of 32 nearest candidates found distinct captures. The public image pools include unidentified contributors, so these checks address image duplication and known recording identity. [Expanded-package overlap review](overlap_review.json)

The distributable files contain timestamps, camera regions and hashes. The private study folder holds the source videos and cropped pixels. The sources provided no explicit Creative Commons license in their downloaded metadata. The authors retain their rights.

[Frozen sampling protocol](protocol.md) · [Source and hold manifest](manifest.json) · [Pixel and manifest hashes](freeze.json) · [Rebuild the pixels](prepare.py)
