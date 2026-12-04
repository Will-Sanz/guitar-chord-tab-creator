# Fret Lab project status

## December 3, 2026

The website serves the guitar-trained MobileNetV2 with nine chord labels, an unknown output and an F detection route. It recognized **18 of 60** independently recorded holds across ten chords, including **18 of 54** in its original vocabulary. The ten-chord candidate added B minor and recognized **15 of 60**, including **13 of 54** on the original nine and **2 of 6** B minor holds. Reaching 75% would require 45 of 60. All 120 decisions reproduced from the trained weights. [Individual predictions](results/award_test_2026_12_03/) · [Colab training and development](results/award_training_2026_12_03/) · [Public demo](https://guitar-chord-tab-creator.vercel.app/)

The final Colab run kept the guitar-trained visual features and retrained the classifier on 2,582 images, including 301 supplemental photos. It recognized **16/48** development performances. A new cohort of three guitarists supplied 30 more performances across all ten chords. The new classifier and website each recognized **12/30 (40%)**, including **0/3** on B minor. A second machine reproduced all 60 decisions. [Colab notebook](https://colab.research.google.com/drive/134KP090bgo3cD4gVhF9btAXZoNKoP5lk) · [Paired predictions](results/award_confirmation_2026_12_03/) · [Per-guitarist explorer](https://guitar-chord-tab-creator.vercel.app/research.html#confirmation)

## November development history

**Updated November 18, 2026:** [Complete research history](report/RESEARCH_LOG.md) · [Website research page](https://guitar-chord-tab-creator.vercel.app/research.html). Website control **15/27 (55.6%)**; strongest unreleased image model **17/27 (63.0%)**, on the same exposed balanced nine-chord development set. No later candidate qualified for deployment. The November 9 report/PDF and original history snapshots remain dated archives.


**Latest strongest-image experiment:** analyzed all9 chords: F0/3 (all confidently C), C/Dm1/3, G/D/A3/3. Preserved the frozen17/27 model and tested narrow F/Dm image corrections, a120-step final-stage visual fine-tune, and one validation-equivalent standard calibration. All remain17/27; all135 frame labels unchanged. [Full per-chord failure analysis and verification](results/nine_goal_2026_11_11/strong_image_repair_2026_11_12/README.md). No website promotion, new data download or paid compute; neural fit24seconds.

**Latest pipeline diagnosis and repair:** the previous coordinate-only head fit48/48 training holds but only4/27 development (8/27 raw argmax); photo fingertip gains were not established on video. Restoring RGB evidence and reusing2,991 existing known-chord fields improves that path to10/27; broader geometry alone6/27. The stronger image control remains17/27; a fixed blend regresses to16/27. [Diagnosis, controlled all-nine retest and checks](results/nine_goal_2026_11_11/chord_context_repair_2026_11_12/README.md). No website promotion, new data, neural-network fit or paid compute. These results do not establish a60% ceiling.

**Latest completed transfer test:** 512 FreiHAND training examples, three pretraining epochs plus two guitar epochs, versus five guitar-only epochs from identical weights. Both score **4/27** across all nine chords, below website15/27. Strict photo fingertip recall improves21.3%→29.0%, but this does not transfer to chord accuracy. Both arms finish in136seconds locally, paid compute zero. [Protocol, results and verification](results/nine_goal_2026_11_11/freihand_pretrain_2026_11_12/README.md). Website unchanged; no fresh final test.

**Latest annotation search:** identified a 1,749-image CC BY fingertip-keypoint lead and rechecked the 926-image fret/string-intersection set. No usable anonymous guitar export obtained; the fret download explicitly requires login, and the no-Roboflow preference remains in force. FreiHAND supplies directly downloadable generic 21-joint supervision but no guitar/chord/contact labels. [Ranked data audit and admission plan](results/nine_goal_2026_11_11/annotated_data_search_2026_11_12/README.md). No new training, accuracy improvement or website change claimed.

**Latest trained detector (November 12):** our two-stage finger/string/fret refinement completed 12 local epochs in six minutes. Finger validation F1 improves .709→.741, but the matched nine-chord pipelines both score **5/27**, below the website15/27. Strict fingertip precision remains insufficient for reliable string assignment. [Training, comparison and verification](results/nine_goal_2026_11_11/finger_string_fret_2026_11_12/README.md). Rejected; website unchanged and >90% goal unmet.

**Latest completed work (November 12):** C/G/D scaling, routing, pairwise specialists and improved neck references do not beat the website: routed variants 7–9/27; released pretrained visual CNN 4/27. Approximate manual string references stay at 5/10 on a training-only E/Am diagnostic, not an all-nine or precise nut/fret test. Research favors joint finger/string/fret localization; no verified ready-to-use nine-chord model was found. [Results and research](results/nine_goal_2026_11_11/RESEARCH_AND_SPECIALISTS_2026_11_12.md). Website unchanged; target unmet.

**Active improvement work:** the strongest candidate reaches **17/27 (63.0%)** on the exposed balanced development set. Expanded licensed data, native crops, a spatial head, cross-performer contrastive training, grouped public photos and transformer fine-tuning have not met the >90% goal. The latest targeted fit uses 3,131 RGB fields, including 477 reviewed Creative Commons video fields from 48 holds across six known creators. No independent final test has opened and the website model is unchanged. Recognition remains vision only; no paid cloud training was used. See the [results, protocol and data attribution](results/nine_goal_2026_11_11/README.md).

**November 11 balanced new-source audit (subsequently exposed development):** the unchanged website model scores **15/27
holds (55.6%)** across three new known video performers, three holds per chord;
F is 0/3. One source later trains only the candidate and is excluded from its
final comparison. On that reserved comparison, the deployed model recognizes **12/18
holds (66.7%)**, with exactly two examples per target chord from two reserved
teaching performers (6/9 each). **F is 0/2**, despite the earlier 11/12 result on
another performer. A third new source supplies failure-analysis/adaptation data
and is excluded from the final score. One 75-second, four-epoch adaptation reaches
8/18 and is rejected. No website model changed. See the [balanced evaluation,
per-chord failures and frozen adaptation](results/balanced_nine_2026_11_11/README.md).
Two final performers do not establish population-level website accuracy.

The hosted demo now supports **G C D A E Em Am Dm F**. It keeps the retained
eight-chord MobileNetV2 head and adds a validation-selected **F-only route**.
The TA's Canny/PiDiNet -> Hough -> merge/filter/prune experiments did not beat
that head across sources. A separate full-network nine-chord fit improved Will
to 27/40 but regressed elsewhere, so it is not deployed.

The selected route preserves all existing chord correct counts on every saved
benchmark: Good Guitarist 9/16, Marty 14/16, tutorial 24/30, Will 2/40 and HF
22/43. With F restored in the original performer labels, the matched released
performer score improves **57/80 -> 68/80**, including **11/12 F holds**. Reserved
F photographs score 1/2. These are small, exposed development comparisons; F
support does not establish dependable arbitrary-video transcription.

See the [complete experiment and promotion evidence](results/ta_edges_2026_11_11/README.md).
Browser inference, correction, playback and export include the F barre reference
`133211`. The local Python `--model eight` and default C/G/D profiles remain the
historical models documented below. The midterm PDF remains the dated November 9
report, not a report of these new experiments.

## November 9 snapshot and local Python profiles

## Working demo and assessment

The site accepts an uploaded video, analyzes the selected fretting-hand region, follows its estimated tabs during playback and seeking, and exports a timed six-string chord sheet. Corrections and reference fingerings cover **G C D A E Em Am Dm**. The original video/audio plays in the browser; classification uses vision only. See [run instructions](WEB_APP.md).

This is a working final-project **prototype with review/correction**, not a dependable transcriber for arbitrary videos. The retained eight-class image model recognizes all eight classes in a small new-source comparison, but fails several classes on other footage. Present the complete transfer results and demonstrate corrections. Exact strumming, rhythm, played voicings and hidden string contacts are not recovered.

Run `web_app.py --model eight` for the eight-chord demo. It loads **model 7**, SHA256 `49d8476632c5544f9d6bd430b83706ce8a8effedc474a1475536106ee835d8fc`. Model 8 is rejected. The command without a model option retains the stronger **C/G/D baseline**; the eight-class head fails its regression guard.

## Accuracy of the retained eight-class model

| Scope | Result | Meaning |
|---|---:|---|
| New Marty teaching videos | **14/16 windows**, 25/32 frames | G/C/D/A/E/Am each 2/2; Em/Dm each 1/2. Both checkpoints and labels frozen before inference. |
| Separate Good Guitarist source | **9/16 windows** | C/Em/Am each 0/2; failure retained. |
| Original tutorial comparison | 24/30 holds | All original examples preserved. |
| User-requested whole-source exclusion | 15/15 holds | Post-score scope decision, not a training gain or fresh test. |
| Repeated Will frame audit | 2/40 frames | Serious C/G/D regression; baseline remains available. |
| Full supplied Em and Am clips | 10/12 and 9/11 sampled frames | Exposed within-recording development; other supplied clips regress. |

The Marty windows last only 0.2 seconds and are strongly correlated, often the same held shape. They test short visible moments, not sustained recognition or transition timing. One instructor is not a population benchmark; identities in third-party photographs remain unresolved. Choosing model 7 after this comparison uses that source for model selection. It cannot support a broad claim of 87.5% accuracy on uploaded videos. See the [full matched comparison](results/eight_chord_centered_2026_11_09/README.md).

The C/G/D baseline retains 39/40 repeated Will frames and 25/30 original tutorial holds. The user-directed exclusion removes **all 15 holds from megan_lesle**, leaving 15/15 on the retained source. Original scores/labels remain intact; exclusion does not improve the model.

## Eight actual fitted model changes

Only fitted model changes count. Acquisition, crop reviews, source exclusion, website/export work, smoothing, timing, recounts and model selection do not add iterations.

| Change | Actual change | Outcome |
|---:|---|---|
| 1 | Nine-output joint kernel with explicit new chord labels | Rejected. |
| 2 | Add image embeddings and 700 Keck examples | Rejected. |
| 3 | Fit a nine-output MobileNet head with additional labeled performance videos | Rejected. |
| 4 | Fine-tune final image-feature blocks | Rejected. |
| 5 | Broader photographs and full-network training | Released video 75/80 holds, but E 0/1, Dm 0/3, no Em; Swift 7/16 windows. Rejected. |
| 6 | Joint kernel with explicit all-eight teaching examples | Good Guitarist 7/16 windows. Rejected. |
| 7 | Full image-network training with those teaching sources | Retained for experimental eight-chord profile, with the limits above. |
| 8 | Consistent detector-centered crops and reflected training views | Good Guitarist 9/16, new Marty 4/16. Rejected. |

The interrupted partial attempt at 8 saved no checkpoint; its identical seed/protocol restart counts once. Checkpoints, hashes, pre-fit protocols, probabilities, class supports, unknowns and failures are preserved: [1](results/basic_chords_2026_11_09/README.md), [2](results/basic_chords_rgb_2026_11_09/README.md), [3/4](results/eight_chord_neural_2026_11_09/README.md), [5](results/eight_chord_broad_2026_11_09/README.md), [6/7](results/eight_chord_teachers_2026_11_09/README.md), [8](results/eight_chord_centered_2026_11_09/README.md).

## Data and verification

New acquisition includes 21 Albert videos with frame-boundary annotations, 700 Keck examples, 463 named-original HF photo candidates, and teaching footage from Swiftlessons, GuitarMasteryMethod, JustinGuitar, Good Guitarist and Marty Music. Only admitted training sources enter the model. Raw media stay ignored; source revisions/URLs, hashes, windows, exclusions and crop decisions are recorded. Albert video 7 is excluded because sampled decoded frames match 13 while its labels are incompatible; container bytes differ. Native images and augmented views are not independent players. MB and official GuiFiR validation/test reserves remain unopened.

A real upload→inference→export test passes from a clean checkout, a new Python 3.10 environment on macOS arm64, and hash-verified public inference assets. The C/G/D integration fixture processes 6.57 seconds in 2.03 seconds. The eight-class profile was checked in the browser with a real Em clip: selection, analysis, playback, seeking, two explicit corrections and downloaded text work. Corrections are not credited to model accuracy. Latest local suite: 151 tests, 21 optional skips; five new data/checkpoint/crop tests pass in the model environment. See [verification receipt](results/upload_site_2026_11_09/verification.json).

The **[public Vercel website](https://guitar-chord-tab-creator.vercel.app)** runs model 7 in the browser; source/checkpoints and the [production verification record](results/vercel_site_2026_11_09/README.md) remain in GitHub. The public Em fixture required three manual corrections, preserved separately from raw predictions. GitHub auto-deployment is not connected because the Vercel GitHub app lacks repository access; direct CLI deployment works. No course submission was made. AI assistance covered implementation, acquisition scripts, provisional label/crop review, training, evaluation and documentation. The team should review musical output, evidence, attribution and course disclosure requirements before submission.
