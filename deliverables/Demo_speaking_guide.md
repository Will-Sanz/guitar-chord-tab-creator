# Fret demo-day speaking guide

Sunday, December 6 is in person from noon to 5 p.m. All three of us attend and speak. We have a five-minute presentation and one minute for questions in the divisional slot. Before our turn, open the local slides, [live studio](https://guitar-chord-tab-creator.vercel.app/#live-studio), the G upload clip and the backup MP4. Check projector or Zoom audio. Our audience can participate without a guitar.

## 0:00–0:25  Will — Why we built Fret

When I learn a song from a guitar video, I keep pausing to see where the player puts each finger. We built Fret to give the player a first draft of the chords. Start with a shape you can recognize, watch what our model sees, then decide what you would keep on the chord sheet.

*Presenter cue.* Open the live studio on the laptop. We use recorded clips. Share computer sound when projecting over Zoom.

## 0:25–1:20  Amiel — Watch the model read a recorded hand

On Will’s G clip the model called this frame E minor. Now pick E major and then E minor. Watch the dot on the G string disappear. Try another chord and play its recording. The outlined box is the image our model sees. The time and the chord beside it update as the recording plays. Pause and open the crop. What part of the guitar gives away where the hand sits?

*Presenter cue.* Let someone choose a chord. Open the studio on the G recording from slide 2. Switch between E and Em or play the audience’s pick, then show the 224-pixel crop. Read the model’s current call as it appears. The diagram is an instructional reference.

## 1:20–2:10  Will — Turn a mistake into a playable sheet

In Transcribe I can bring my own video. I mark the fretting hand and the nearby neck, then ask Fret to create tabs. The classifier uses the picture. It samples five times a second and joins consecutive matching predictions. On our saved G major example the nine-chord model called it E minor. I can jump to that point, change the chord, replay it and download the result. The diagram gives one common way to play it.

*Presenter cue.* Use the prepared G clip in Transcribe. Seek to its segment, select the correct chord and show Download .txt.

## 2:10–3:15  Sachith — What happened when we added guitarists?

Our first five-chord model mistook every A minor control for E or E minor. We tried naming outside chords, matching shapes on the same camera, and training on tight and wide crops from the same frame. For the last experiment we added 78 previously scored holds from six more guitarists. Those six became training players. In each batch, 24 of 32 examples stayed exactly the same. The last eight slots showed the same chords, played by either our original musicians or the six additional ones. Both fits got 16 of 31 targets on development. The broader group made one fewer false accept and won our selection rule. Its browser export matched all 49 development decisions.

*Presenter cue.* Point to the two rows. Development selected the checkpoint. The final recording set was still unopened.

## 3:15–4:20  Sachith, then Amiel — One hold short

Sachith: We registered our last two models before scoring three new guitarists. Each played all five target chords twice, for 30 holds, plus 9 controls. The website got 14 of 30. The model trained with two crop views got 20. The model trained with six more musicians got 22, or 73.3 percent. Amiel: That is 8 more correct holds than the website on the exact same recordings. It also guessed a named chord on 4 unsupported holds, the same number as the website. We needed 23 correct to reach 75 percent. We kept the nine-chord website model. You can see why that matters by trying the next clip yourself.

*Presenter cue.* Point to 22/30 and 23 required. If asked about 25/30, it forces one of the five names on every target and removes the model’s ability to abstain. The two candidates used the same new participants. Open Game with its answer hidden.

## 4:20–5:00  Amiel, then Will — Let the room play

Amiel: Here is the last challenge. Watch the hand or use the clue. Which do you think Will played: A major, A minor or E minor? I’ll give you five seconds. The answer is A minor. On this recording our saved nine-chord website model got it right, and the earlier staged model guessed A major. Will: You can scan to try another take or bring your own recording. Which prediction would you like to inspect?

*Presenter cue.* Open Take 05 in Game with its answer hidden. Collect a show of hands or let people vote on their phones. Wait five seconds and reveal. Save the last divisional minute for questions.

## Playback and course submission

Our 72-second backup opens in the live studio. The G/Em prediction starts at 0:08, upload at 0:17, Colab iterations at 0:26 and our first five-chord test at 0:35. The game starts at 0:52, reveals A minor at 1:01 and shows the QR code at 1:08. Open the [local video](Fret_Demo_Backup.mp4), [captions](Fret_Demo_Captions.vtt) and [transcript](Fret_Demo_Transcript.txt) before presenting. The [PDF slide deck](Group26_Demo_Slides.pdf) also opens offline. The same prerecorded demo can accompany the December 10 Gradescope submission. Include the final report, code, slides and supporting materials. Staff allow experiments to continue after Demo Day through the report deadline. [Working demo and slides](https://edstem.org/us/courses/102667/discussion/8562669) · [Final deadline and timeline](https://edstem.org/us/courses/102667/discussion/8573373) · [Video reuse](https://edstem.org/us/courses/102667/discussion/8584698)

## Peer participation

Each of us evaluates the other teams in the division, asks at least one question at another demo and completes the finalist award ballot. If a team tests people or scenes it did not train on, ask which predictions changed most. [Demo Day schedule](https://edstem.org/us/courses/102667/discussion/8536152) · [In-person attendance](https://edstem.org/us/courses/102667/discussion/8443624) · [How to explain iterations](https://edstem.org/us/courses/102667/discussion/8530234)

## If someone asks

- **Is that really running live?** The performance is a recorded clip. The browser crops and classifies the actual frames as they play. Move the box or pause on a frame to see what the model reads.
- **Why did the other study get 88%?** They used five chords including F, plus a dedicated fretboard detector, and measured still photos. We copied the crop and lighting ideas into our MobileNetV2 and counted video holds from new guitarists once per hold.
- **Why include the G miss?** It makes the model’s input visible. It also shows why we built an editor. A person can correct the call and keep the timing the model produced.
- **What does the tab tell us?** It’s a standard way to play each recognized chord. We infer the chord label from the picture and map it to a reference fingering.

[Studio](https://guitar-chord-tab-creator.vercel.app/#live-studio) · [Transcribe](https://guitar-chord-tab-creator.vercel.app/#transcribe) · [Results](https://guitar-chord-tab-creator.vercel.app/#project) · [Game](https://guitar-chord-tab-creator.vercel.app/?take=take-05#challenge) · [Five-chord notebook](https://colab.research.google.com/drive/1IkoLDvAqlWVu6gqHzhbcTXyWyu_4mjPS)

[Expanded training notebook](https://colab.research.google.com/drive/1_qZj6RQ3RRZwiATxkQY1nF0cZzNwWClH)

[Matched-camera training notebook](https://colab.research.google.com/drive/1tEfVY1vOKGwHICLzANBjVnF_8zhMsUOn) · [Executed matched-camera cell](https://colab.research.google.com/drive/1_qZj6RQ3RRZwiATxkQY1nF0cZzNwWClH#scrollTo=dvE8NW7PgGoK)

[Paired-view training notebook](https://colab.research.google.com/drive/11msCLByNn1usHRv_WCpLqfwVaGcbOTUv) · [Executed paired-view cell](https://colab.research.google.com/drive/1_qZj6RQ3RRZwiATxkQY1nF0cZzNwWClH#scrollTo=yW2dw5GPlNJf)

[Six-guitarist training notebook](https://colab.research.google.com/drive/11CnNDQP8wSmzmv5UcR5fgKqMXACQI_fw) · [Executed training](https://colab.research.google.com/drive/1_qZj6RQ3RRZwiATxkQY1nF0cZzNwWClH#scrollTo=E3Ur6d43n7YM) · [Joint model evaluation](https://colab.research.google.com/drive/1_qZj6RQ3RRZwiATxkQY1nF0cZzNwWClH#scrollTo=JeuoRQ1GooKD)
