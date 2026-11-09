Group information

CIS 5810, Group 26. Midterm Project Report, November 9, 2026.

Amiel Shah - amiels@wharton.upenn.edu
Sachith Mankala - sachithm@engineering.upenn.edu
Will Sanz - willsanz@engineering.upenn.edu

Project title and summary

Fret: Video-to-Guitar Chord Tabs

This project develops a computer-vision system that converts an uploaded guitar video into a timed chord sheet. After the video is analyzed, reference tablature follows playback, allowing the viewer to seek through the recording, correct chord estimates, and export a readable arrangement. The system estimates visible chord shapes and changes rather than individual sounded notes, exact voicings, strum patterns, or rhythm. The upload, hand-region selection, synchronized display, correction, and export workflow has been implemented. The current eight-chord model remains experimental because recognition performance varies across recording sources.

Goals and target audience

The project aims to support G, C, D, A, E, Em, Am, and Dm and to provide a practical way to learn a visible chord progression from a recording. Its target audience is beginning and intermediate guitarists who want to follow a performance and retain a chord sheet that another guitarist can read and play. The intended demonstration assumes standard tuning, no capo, and a clear, approximately stationary view of the fretting hand. Manual review is part of the workflow, and reliable recognition across unfamiliar players and recording conditions remains a development goal.

Project pipeline

The pipeline decodes the uploaded video and samples frames at 5 Hz. The viewer selects a region containing the fretting hand and nearby guitar neck. Each crop retains its field of view when resized and centered in a padded 224 x 224 RGB image, followed by ImageNet normalization. The retained MobileNetV2 image classifier predicts one of the eight target chords or an unknown class, using a fixed 0.4 output-score cutoff. The stronger historical C/G/D joint-relationship model is preserved separately as a reference.

Predictions are converted into a timeline by requiring two matching known-chord samples before a change is accepted. The change is backdated to the first supporting sample, while an unknown prediction clears the current estimate immediately. Reference open-chord fingerings are synchronized with video playback and seeking. Users can correct individual sections before downloading a timed text arrangement or printing the chord sheet. The exported fingerings form a playable reference arrangement; they are not verified measurements of the player's physical string and fret contacts.

Training draws on publicly accessible material from manuelkeck/Guitar_Chord_Classifier, dduka/guitar-chords, released Albert videos and annotations, and guitar teaching videos. Native training fields are distinguished from augmented views, and repeated video frames are not treated as independent performances. Source media remain local where redistribution terms are restrictive or unclear. Protocols, weights, hashes, predictions, and rejected runs are preserved in GitHub. Conversion of the existing checkpoint for browser inference does not constitute an additional training iteration.

Baseline results

The original hand-landmark approach recognized 5 of 63 supplied test images, an accuracy of 7.9%. A subsequent appearance classifier recognized 48 of 63 images, or 76.2%, compared with 46 of 63 using intensity features alone. This established appearance-based classification as a useful initial baseline when the landmark pipeline was unreliable. Because these supplied images had already been inspected during development, the results are exploratory rather than an independent estimate of performance on unfamiliar recordings. [1]

Later comparisons use three distinct evaluation units: 30 two-frame tutorial holds, 40 frames from Will's recordings, and 43 Hugging Face chord photographs. These denominators are reported separately rather than pooled into one accuracy. Frames from the same source or held chord are correlated, and overlap between people appearing in public photographs and other sources remains unresolved. Timing measurements from model-only experiments exclude decoding, startup, the interface, and physical chord-transition latency; they therefore do not establish end-to-end real-time performance.

Results from development iterations

The following eight development iterations were selected because they explain the project's progression from appearance-based recognition to structured hand representations and expanded chord coverage. Each involves a change to a fitted model or learned representation. Data audits, source exclusion, crop corrections, model export, and website development are not counted as additional training iterations.

The first iteration fitted a 3-nearest-neighbor classifier using coarse crop intensities and Canny edge density, with the edge weight selected on 100 validation images. It recognized 48 of 63 supplied test images, compared with 46 of 63 for intensity alone and 5 of 63 for the original landmark pipeline. The improvement showed that simple appearance features could provide a practical baseline, but performance on the supplied image set did not establish transfer to a new player. [1]

The second iteration fitted an appearance model to frames from the supplied recordings. The model correctly classified all 48 sampled third-strum frames, but a background-only control also achieved 48 of 48. The clips came from the same five original recordings rather than 15 independent takes. This result showed that a perfect within-recording score could reflect scene cues and motivated evaluation that separates training and evaluation sources. [2]

The third iteration trained a supervised MobileNetV2 hand-crop classifier using 51 training holds from four instructors, with whole-instructor cross-validation. The selected fine-tuned model recognized 17 of 30 external tutorial holds, compared with 19 of 30 for its frozen-backbone head, and recognized none of the 10 C holds. Improvement during internal model selection did not transfer to the external instructors. The candidate failed its promotion criteria, demonstrating the importance of source separation and per-chord evaluation. [3]

The fourth iteration trained MobileNetV2 classifiers on the cleaned C/G/D subset of dduka/guitar-chords, using 193 training and 87 validation photographs. The fine-tuned model recognized 31 of 43 supplied test photographs, but only 15 of 30 tutorial holds: C 9/10, G 0/10, and D 6/10. Although C recognition improved, the loss of G recognition prevented the model from replacing the reference. The experiment demonstrated that better photograph performance did not necessarily improve video recognition or transfer to unfamiliar players. [4]

The fifth iteration fitted chord-classification heads on frozen pretrained DINOv2 ViT-S/14 features, selecting head settings through instructor cross-validation. The transformer backbone was not fine-tuned. The selected configuration recognized 14 of 30 tutorial holds, with C 1/10, G 6/10, and D 7/10, compared with 20 of 30 for the RGB reference. This configuration was rejected because a larger pretrained representation alone did not resolve the relevant hand-shape ambiguity. [5]

The sixth iteration trained a joint-heatmap and five-finger contact network using expanded public hand and contact data. Monitoring joint error improved from 16.44 to 13.80 pixels on 128-pixel inputs, but contact F1 remained below an always-contact predictor. Guitar chord preservation checks also failed, and C-correction branches were disabled. The experiment was rejected as a chord-recognition improvement. It showed that better component-level localization did not guarantee useful chord predictions and that generic joint and contact labels did not directly identify guitar string and fret contacts. [6]

The seventh iteration fitted a nonlinear radial-basis classifier to relationships among estimated 2D and 3D hand joints while keeping the hand-estimation backbones frozen. It recognized 25 of 30 original tutorial holds, with C 5/10, G 10/10, and D 10/10; 39 of 40 Will frames, with C 12/13, G 13/13, and D 14/14; and 29 of 43 Hugging Face photographs. The prior 2D classifier recognized 35 of 40 Will frames but had higher Hugging Face G recall, at 12/14 compared with 10/14. Relative finger geometry was therefore promising, although the improvement depended on the source and did not establish verified contact recovery. This model remains the leading three-chord reference. [7]

The eighth selected iteration expanded the image model to eight basic chords plus unknown and fine-tuned all image-network blocks for eight fixed epochs with source, class, and capture balancing. The retained model, identified as model 7 in the eight-chord experiment records, used 2,593 native training fields before augmentation from public photographs and released or teaching videos. No supplied Will recordings were included in training. On the later Marty comparison, it recognized 14 of 16 short windows and 25 of 32 individual frames. G, C, D, A, E, and Am each scored 2/2 windows, while Em and Dm each scored 1/2. However, it recognized only 9 of 16 Good Guitarist windows, including 0/2 for C, Em, and Am, and only 2 of 40 frames in the historical Will audit. These results support experimental eight-chord coverage but not robust transfer. The model is retained for the reviewable demo rather than as a replacement for the C/G/D reference. [8]

The Marty windows last 0.2 seconds and often sample the same held shape, so the 14/16 result does not represent 16 independent performances or general video accuracy. Both candidate checkpoints were frozen before this comparison, but selecting model 7 afterward makes the source part of development evidence. A subsequent centered-crop model, identified as model 8, was rejected because its stronger results on some repeated checks did not outweigh its failures on Marty. Labels inferred from teaching speech and diagrams remain provisional, and no human-verified guitar-contact ground truth is claimed.

A post-evaluation exclusion of one instructor source left 15 of 15 correctly recognized tutorial holds for both model 7 and the three-chord reference. Because this exclusion followed inspection of errors, the original 30-hold results are retained, and the smaller denominator is not presented as a model improvement. Similarly, smoothing, corrected exports, and successful interface tests are not counted as evidence of improved recognition accuracy.

Timeline, milestones, and member responsibilities

By November 9, the project had implemented the initial baselines, source-transfer studies, geometry models, eight-chord training, and the upload and export prototype. Team review of source labels, musical output, and reported claims remains necessary.

From November 9 through November 13, the planned milestone is to review source labels, failure cases, and supported demonstration conditions. Proposed responsibilities assign Amiel to data acquisition and source auditing, Sachith to model comparisons and experiments, and Will to integration and evaluation. From November 14 through November 19, all members will review comparisons, confirm contributions, and prepare the final midterm PDF, with Will coordinating report integration. The midterm report is due November 20; submission and any TA consultation remain pending.

From November 21 through December 5, the team plans to test supported video conditions, rejection behavior, transition timing, and demonstration reliability. Future experiments will be counted only after an actual model change has been fitted and evaluated. Final project demo day is scheduled for December 6, approximately noon to 5 PM according to the staff reminder, subject to confirmation of the final schedule.

The responsibilities above are proposed assignments rather than a verified record of completed individual contributions. Codex provided substantial assistance with research, code, training, evaluation, and report drafting. The team should review the evidence, confirm individual contributions, and follow the course's disclosure requirements before submission.

[1]: https://docs.google.com/document/d/1ip5qwj2XIlcdsgVCFGWnRH73giovuEPSHfQSSwpKh1Q/edit?tab=t.u6s2jh59k64i
[2]: https://docs.google.com/document/d/1ip5qwj2XIlcdsgVCFGWnRH73giovuEPSHfQSSwpKh1Q/edit?tab=t.rkj6d7bt7x41
[3]: https://docs.google.com/document/d/1ip5qwj2XIlcdsgVCFGWnRH73giovuEPSHfQSSwpKh1Q/edit?tab=t.bfdyg3uuc3ny
[4]: https://docs.google.com/document/d/1ip5qwj2XIlcdsgVCFGWnRH73giovuEPSHfQSSwpKh1Q/edit?tab=t.drzz3qjvau0k
[5]: https://docs.google.com/document/d/1ip5qwj2XIlcdsgVCFGWnRH73giovuEPSHfQSSwpKh1Q/edit?tab=t.55o3u18892ke
[6]: https://docs.google.com/document/d/1ip5qwj2XIlcdsgVCFGWnRH73giovuEPSHfQSSwpKh1Q/edit?tab=t.f10zznbgv7xw
[7]: https://docs.google.com/document/d/1ip5qwj2XIlcdsgVCFGWnRH73giovuEPSHfQSSwpKh1Q/edit?tab=t.hjzr75yi9hx1
[8]: https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/17a29a767c244f2ae3bfa5285ac41a1d8eadf794/results/eight_chord_centered_2026_11_09/README.md
