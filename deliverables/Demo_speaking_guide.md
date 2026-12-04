# Fret demo-day speaking guide

The divisional slot allows six minutes including questions. The six cues below use five minutes, with one minute left for questions. Open the website, editable deck, slide PDF and backup video before screen sharing.

## 0:00–0:25  Will — Fret

Imagine learning a song from a guitar video. You hear the change, rewind, pause, and still cannot quite see which strings the player is pressing. We built Fret to follow the fretting hand and turn that recording into a chord sheet you can replay and edit. First, we want your guess.

*Presenter cue.* Show the cover and advance to the audience challenge.

## 0:25–1:15  Amiel — Ask the audience

Watch this player form one chord. Who thinks it is A major? A minor? E minor? Here is a fingering clue. From the lowest string up, it goes muted, open, two, two, one, open. It is A minor. On this team recording, the website baseline picked A minor and our earlier nine-chord staged model picked A major. You could use the sound. Both models received only pictures of the hand.

*Presenter cue.* Show the QR code to open the same challenge on phones. Play the A minor clip, collect votes and allow five seconds before revealing. The pre-recorded fallback reveals at 0:16.

## 1:15–2:05  Sachith — Follow one video frame

Here is how one picture becomes a prediction. The player selects a region containing the fretting hand and the nearby guitar neck. Five times a second, the browser crops that area, fits it inside a square and runs MobileNetV2. Look at this example. Will played D major, but the baseline chose D minor. The last finger changes the chord. We preserve uncertainty with an unknown output. Two matching known samples establish a change in the timeline. The displayed diagram is a common fingering a learner can try.

*Presenter cue.* Point to the hand box, the square input and the predicted label in that order.

## 2:05–3:10  Sachith — Explain the three iterations

Two validation guitarists played nine chords once each. In the table, adding thirty training holds and adjusting brightness both left the total at three. Training the classifier head first and gradually unfreezing the network reached four of eighteen on two seeds. The website got five. Then we kept MobileNetV2 and added B minor. We ran two more eighteen-epoch fits in Colab. Starting with our earlier guitar weights recognized 7 of twenty-one development holds. Adding published fretboard photos recognized 6. Both fits selected epoch three. We took the first checkpoint to the new test.

*Presenter cue.* Trace the earlier training rows, then introduce the ten-chord study. Hand off to Will.

## 3:10–4:20  Will — Show the correction

Let’s try the G recording. Listen once and watch the hand near the nut. This time the website baseline called it E minor. Every sampled frame agreed with that wrong answer. The earlier nine-chord staged model did recognize G. I can seek straight to the segment, set the chord to G, replay it and export the sheet. The quiz replays saved decisions. The upload workspace runs inference in the browser on the video you choose.

*Presenter cue.* Play the G example, take one guess, reveal, then correct a segment in the workspace and open the export. If the site stalls, play the local MP4 from 0:27, or show its export sequence from 1:09.

## 4:20–5:00  Amiel, then Will — Close and take questions

Amiel: Each new guitarist played each chord twice. On 60 holds, the ten-chord model recognized 15, or 25 percent. The website recognized 18. The candidate got 2 of 6 B minor holds. On the original nine chords it scored 13 of 54 versus the website’s 18. The ten-chord target was 45 correct. The website keeps its nine-chord model. Will: Scan to try a recorded example or upload your own guitar video. You can replay and edit the chord sheet. What would you like us to show again?

*Presenter cue.* Amiel states the evaluation, then Will closes. Reserve the remaining divisional minute for questions.

## Playback backup

Play the [local MP4](Fret_Demo_Backup.mp4) with computer sound shared. The A minor reveal is at 0:16, the G major reveal at 0:35, the training comparison at 0:55 and the upload workflow at 1:09. The full 60-performance result starts at 1:18. The [captions](Fret_Demo_Captions.vtt) and [transcript](Fret_Demo_Transcript.txt) cover the spoken narration and guitar strums. The [slide PDF](Group26_Demo_Slides.pdf) opens offline.

## Participation

All three members speak. Each presenter should evaluate the other teams in the division and complete the award ballot after the final round. Ask a question at another demo, such as how results changed when the team tested a new person or scene.

[First audience recording](https://guitar-chord-tab-creator.vercel.app/?take=take-05#challenge) · [G recording](https://guitar-chord-tab-creator.vercel.app/?take=take-01#challenge) · [Recorded Colab examples](https://colab.research.google.com/drive/1JYsV2WlCwC1_mbaeGSAVNpDY5ZiugMau) · [Ten-chord Colab](https://colab.research.google.com/drive/1essIDBlS23Lwjd4UjdnH9IO8opiKE1aB) · [Full-test evidence](https://github.com/Will-Sanz/guitar-chord-tab-creator/tree/main/results/award_test_2026_12_03)
