# Fret Lab demo-day speaking guide

Plan for 3 minutes 20 seconds of slides and 1 minute 40 seconds on the website. The next minute belongs to the audience for questions. Bring the presentation laptop. Before the session, open the slides, the three website tabs below, and the Performance backup. Test Zoom screen sharing with **Share sound** enabled. Leave the audience round unanswered.

## 0:00–0:18 — Will opens

**Slide 1.** “When I try to learn a song from a video, I keep pausing to see where the guitarist puts their fingers. We built Fret to turn that video into a chord sheet I can play and correct.”

## 0:18–0:40 — Will explains what the viewer sees

**Slide 2.** Point to the fretting hand and the tab beside it. “The recording plays on the left. On the right, each new column shows when Fret thinks the chord changed. At the end, I can open the whole sheet.” Save playback for the website.

## 0:40–1:05 — Will walks through one frame

**Slide 3.** “I mark the fretting hand and the frets around it. Fret samples five frames per second and pads the crop to a 224-by-224 image. The model names the chord from the picture. We then look up a standard way to play it. On my D recording it guessed G. I can change that label and keep the timing.”

## 1:05–1:25 — Amiel explains a missed chord

**Slide 4.** Point to the same string in each still. “Look at the G string. For E major, the index finger presses the first fret. For E minor, the string rings open. The fingers on A and D stay put. That one finger can disappear behind the hand at a different camera angle.” These pictures show standard fingerings.

## 1:25–2:05 — Sachith describes the training experiments

**Slide 5.** “Our nine-chord website got 15 of 27 at midterm on familiar players. After midterm we tried adding examples, changing the lighting, and training in stages. The staged run gained one hold on development. Adding B minor gave us 15 of 60 on a ten-chord test. The website got 18 on those same holds. On a shared five-chord test, the website got 14 of 30, a model trained with two crops got 20, and a model trained with six more guitarists got 22. That last score was 73% on those three new players.”

If someone asks, those same five-chord weights later scored 16/30 and 11/30 on two different groups. Each score counts a sustained chord once.

## 2:05–2:37 — Amiel explains the model and data

**Slide 6.** “We chose MobileNetV2 because it can run in the browser while the video plays. We trained the website’s eight-chord core on 2,593 crops and added a separate check for F. For the five-chord experiment we used labeled recording frames and chord photos. Six more players added 390 frame examples, bringing the training set to 1,734. We tested on other guitarists to see if the model recognized a new hand.”

The website uses an eight-chord classifier with a separate route for F. The 1,734-example count belongs to the five-chord experiment. [Final report, pp. 2 and 15–19](Group26_Final_Project_Report.pdf)

## 2:37–3:20 — Sachith explains the release decision

**Slide 7.** “Ten new guitarists gave us 25 target holds, five per chord. Our five-chord model got 12. Choosing one representative frame also got 12. A closer crop recovered one C and reached 13. E and E minor each stayed at one out of five. The website got 11 of the 25. On five other grips, the closer crop guessed one of our five target names four times. The website did that twice. We kept the nine-chord website for its wider vocabulary, and we let the player correct a miss. Will, let’s try it.”

## 3:20–5:00 — Switch to the website

| Time | Speaker | Website action |
| --- | --- | --- |
| 3:20–4:07 | Will | Start the 32-second Performance clip with sound. Point to the predictions as the hand moves. When it finishes, open **Full Tab Sheet**. Andy’s lesson also supplied training footage, so this is a product example. The test sets used other guitarists. [Performance](https://guitar-chord-tab-creator.vercel.app/) |
| 4:07–4:30 | Will | Switch to Upload with the team’s D clip already analyzed. Change the predicted G to D, then show the timed sheet and download control. [Upload](https://guitar-chord-tab-creator.vercel.app/upload.html) |
| 4:30–5:00 | Amiel | Show the mystery hand. Ask, “A major, A minor or E minor?” Give the room five seconds, then submit A minor and reveal the result. The B string at fret one is the clue. Invite questions. [Audience round](https://guitar-chord-tab-creator.vercel.app/challenge.html?take=take-05) |

## If the website stalls

Open the matching MP4 in the laptop’s video player. The recordings show the real website in action. The guitar clip includes sound. The edit and audience recordings include captions. [Performance, 37 seconds](demo-media/Fret_Performance.mp4) · [Upload and edit, 7 seconds](demo-media/Fret_Upload_and_Edit.mp4) · [Audience round, 8 seconds](demo-media/Fret_Audience_Challenge.mp4)

The [seven-second E-to-Em illustration](demo-media/Fret_E_to_Em.mp4) and [narrated overview](Fret_Demo_Backup.mp4) are also available separately. The overview shows an earlier studio and evaluation. Use the final slide for the current test results.

## Event and submission

All three members attend, speak, evaluate other teams in their division, ask a question at another demo, and vote in the award round. Submit the report, code, slides, demo video and supporting files through Gradescope by December 10. [Course announcement](https://edstem.org/us/courses/102667/discussion/8536152) · [Deadline and timeline](https://edstem.org/us/courses/102667/discussion/8573373) · [Video guidance](https://edstem.org/us/courses/102667/discussion/8584698)
