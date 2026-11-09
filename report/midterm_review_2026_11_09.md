# Fret: Video-to-Guitar Chord Tabs

CIS 5810 | Group 26 | Midterm Project Report | November 9, 2026

## Group information

Amiel Shah - amiels@wharton.upenn.edu
Sachith Mankala - sachithm@engineering.upenn.edu
Will Sanz - willsanz@engineering.upenn.edu

## Project summary, goals and audience

We are developing a computer-vision tool that turns an uploaded guitar video into a timed chord sheet. After analysis, the displayed reference tablature follows video playback; the viewer can seek, correct chord estimates, and export a readable arrangement. The target vocabulary is G, C, D, A, E, Em, Am and Dm. The audience is beginning and intermediate guitarists who want to learn a visible chord progression from a recording.

The intended demo uses standard tuning, no capo, and a clear, approximately stationary view of the fretting hand. It estimates chord shapes and changes, rather than individual sounded notes, exact voicings, strum patterns or rhythm. Manual review remains part of the workflow. Eight-chord coverage is implemented as an experimental profile; broad new-player reliability has not been demonstrated.

## Project pipeline

1. Decode an uploaded video and sample frames at 5 Hz.
2. Use the viewer-selected hand/neck region, preserving the crop's field of view in a padded 224 x 224 RGB input with ImageNet normalization.
3. Run the retained eight-class MobileNetV2 classifier, with an additional unknown output and a fixed 0.4 confidence cutoff. Separately preserve the stronger historical C/G/D joint-relationship model as a reference.
4. Require two matching known-chord samples before changing the timeline, backdating to the first supporting sample; unknown predictions clear the estimate immediately.
5. Synchronize reference open-chord fingerings to playback. Allow corrections before timed text export or printing. These fingerings are a playable arrangement, not recovered physical string/fret contacts.

## Baseline and evaluation design

The original hand-landmark approach recognized 5/63 supplied test images (7.9%). The appearance baseline below reached 48/63 (76.2%). These supplied images had already been inspected, so the scores are exploratory. Later comparisons use distinct units: 30 two-frame tutorial holds, 40 Will frames, or 43 HF photos. We report their denominators separately and do not pool them into one accuracy. [1]

## Selected model iterations: appearance and transfer

### Selection rule

The following eight experiments were selected for the lessons they contributed, not just their highest scores. Each changes a fitted model or its learned representation. Data audits, source exclusion, crop corrections, model export and website development are not counted as additional training iterations. Historical notes tab numbers identify evidence, not eight consecutive runs.

### 1. Appearance classifier with edge features

Change: fit 3-nearest-neighbor classification using coarse crop intensities plus Canny edge density; select the edge weight on 100 validation images. Result: 48/63 supplied test images, compared with 46/63 for intensity alone and 5/63 for the original landmark pipeline. Lesson: simple appearance provides a useful baseline when hand localization fails, but this image benchmark does not establish transfer to a new player. [1]

### 2. Matched-recording classifier

Change: fit the appearance model to frames from the supplied recordings. Result: 48/48 sampled third-strum frames were classified correctly, but a background-only control also achieved 48/48. These clips came from the same five original recordings; they were not 15 independent takes. Lesson: a perfect within-recording score can reflect scene cues, motivating source-separated evaluation rather than a claim of solved chord recognition. [2]

### 3. Source-separated MobileNetV2 fine-tuning

Change: train a supervised hand-crop classifier using 51 training holds from four instructors, with whole-instructor cross-validation. Result: the selected fine-tuned model recognized 17/30 external tutorial holds, versus 19/30 for its frozen-backbone head; C recall was 0/10. Its internal improvement did not transfer. Lesson: model selection must preserve source separation and evaluate every chord. The candidate failed its promotion criteria. [3]

### 4. Fine-tuning on public chord photographs

Change: train compatible MobileNetV2 heads on the cleaned C/G/D portion of dduka/guitar-chords, using 193 training and 87 validation photos. Result: the fine-tuned model recognized 31/43 supplied test photos, but only 15/30 tutorial holds: C 9/10, G 0/10, D 6/10. Lesson: recovering C while losing G is not a usable replacement. Better photo performance did not solve video or new-player transfer. [4]

## Selected model iterations: geometry and coverage

### 5. DINOv2 transformer feature classifier

Change: fit chord-classification heads on frozen pretrained DINOv2 ViT-S/14 features, selecting head settings by instructor cross-validation. The transformer backbone itself was not fine-tuned. Result: 14/30 tutorial holds (C 1/10, G 6/10, D 7/10), compared with 20/30 for the RGB reference. Lesson: a larger pretrained representation alone did not address the relevant hand-shape ambiguity; this configuration was rejected. [5]

### 6. Expanded joint/contact supervision

Change: train a joint-heatmap and five-finger contact network using expanded public hand/contact data. Result: monitoring joint error improved from 16.44 to 13.80 pixels on 128-pixel inputs, but contact F1 still trailed an always-contact predictor. Guitar chord preservation checks failed, and C-correction branches were disabled. Lesson: a component metric can improve without useful chord recognition; generic joints and contact labels do not directly specify guitar string/fret contacts. This was a rejected transfer experiment. [6]

### 7. Hybrid 2D + 3D finger-relationship classifier

Change: fit a nonlinear radial-basis classifier using relationships among estimated 2D and 3D hand joints; the hand-estimation backbones remain frozen. Result: 25/30 original tutorial holds (C 5/10, G 10/10, D 10/10), 39/40 Will frames (C 12/13, G 13/13, D 14/14), and 29/43 HF photos. The prior 2D head had 35/40 on Will but better HF G recall (12/14 versus 10/14). Lesson: relative finger geometry is promising, but the benefit is source-dependent and does not recover verified contacts. Retain this as the leading three-chord reference. [7]

### 8. Eight-chord image model with teaching supervision

Change: expand the retained image model to eight basic chords plus unknown, fine-tuning all image-network blocks for eight fixed epochs with source/class/capture balancing. Model 7 uses 2,593 native training fields before augmentation, drawn from public photos and released/teaching videos; no supplied Will recordings are admitted to training. Result: on the later Marty comparison, it recognized 14/16 short windows (25/32 individual frames): G/C/D/A/E/Am 2/2 each and Em/Dm 1/2 each. However, it scored only 9/16 on Good Guitarist (C/Em/Am 0/2) and 2/40 on the historical Will frame audit. Lesson: vocabulary coverage is achieved, but robust transfer is not. Keep it as an experimental, reviewable demo profile, not a replacement for the C/G/D reference. [8]

## Evaluation limits, milestones and responsibilities

### What the results establish

The Marty windows last 0.2 seconds and often share a held shape, so 14/16 is not 16 independent performances or general video accuracy. Both candidate checkpoints were frozen before that comparison, but selecting model 7 afterward makes the source development evidence. A later centered-crop model 8 was rejected; its stronger scores on some repeated checks did not outweigh its failures on Marty. Public photo-person overlap remains unresolved. Labels inferred from teaching speech/diagrams are provisional; no human-verified guitar-contact ground truth is claimed.

The requested removal of one instructor source leaves 15/15 tutorial holds for model 7 and the three-chord reference. This exclusion followed inspection of errors. We retain the original 30-hold results and do not present the smaller denominator as a model improvement. Neither smoothing, a corrected export nor a successful website test is an accuracy experiment.

### Data, reproducibility and current implementation

Training includes publicly accessible material from manuelkeck/Guitar_Chord_Classifier, dduka/guitar-chords, the released Albert videos/annotations, and several guitar teachers. Native fields and augmented views are distinguished; repeated video frames are not independent examples. Public availability does not imply unrestricted redistribution: downloaded source media remain local, with source records and review limits preserved. Original protocols, weights, hashes, predictions and rejected runs are retained in GitHub. Browser model conversion uses the existing checkpoint and adds no training iteration.

The upload, region selection, playback-synced chord display, correction and export workflow is implemented. Reference tablature remains subject to review. Timing measurements from model-only experiments exclude decoding, startup, UI and physical transition latency; they do not establish end-to-end real-time accuracy.

### Timeline and planned member responsibilities

Through Nov 9: baselines, source-transfer studies, geometry models, eight-chord training and upload/export prototype are implemented; team review of labels and claims remains.
Nov 9-13: review source labels, failure cases and supported demo conditions. Proposed leads: Amiel, data/source audit; Sachith, model comparisons; Will, integration and evaluation.
Nov 14-19: freeze comparisons, verify the report, review contributions and prepare the final PDF. All members; Will coordinates report integration.
Nov 20: midterm PDF due. Team submission and any TA consultation remain pending.
Nov 21-Dec 5: test supported video conditions, rejection behavior, transition timing and demonstration reliability. All members; do not pre-count future experiments.
Dec 6: final project demo day, approximately noon-5 PM per the staff reminder; confirm the final schedule.

### Evidence and assistance disclosure

Results [1]-[7] refer to the linked training-notes tabs. Result [8] is supplemented by the preserved eight-chord model records in the repository. Group details and proposed roles originate in the project proposal. Roles above are planned responsibilities, not verified completed individual contributions. Codex assisted substantially with research, code, training/evaluation and report drafting; the team should review the evidence, confirm contributions and follow course disclosure requirements before submission.

Evidence: [1]: https://docs.google.com/document/d/1ip5qwj2XIlcdsgVCFGWnRH73giovuEPSHfQSSwpKh1Q/edit?tab=t.u6s2jh59k64i
[2]: https://docs.google.com/document/d/1ip5qwj2XIlcdsgVCFGWnRH73giovuEPSHfQSSwpKh1Q/edit?tab=t.rkj6d7bt7x41
[3]: https://docs.google.com/document/d/1ip5qwj2XIlcdsgVCFGWnRH73giovuEPSHfQSSwpKh1Q/edit?tab=t.bfdyg3uuc3ny
[4]: https://docs.google.com/document/d/1ip5qwj2XIlcdsgVCFGWnRH73giovuEPSHfQSSwpKh1Q/edit?tab=t.drzz3qjvau0k
[5]: https://docs.google.com/document/d/1ip5qwj2XIlcdsgVCFGWnRH73giovuEPSHfQSSwpKh1Q/edit?tab=t.55o3u18892ke
[6]: https://docs.google.com/document/d/1ip5qwj2XIlcdsgVCFGWnRH73giovuEPSHfQSSwpKh1Q/edit?tab=t.f10zznbgv7xw
[7]: https://docs.google.com/document/d/1ip5qwj2XIlcdsgVCFGWnRH73giovuEPSHfQSSwpKh1Q/edit?tab=t.hjzr75yi9hx1
[8]: https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/17a29a767c244f2ae3bfa5285ac41a1d8eadf794/results/eight_chord_centered_2026_11_09/README.md
