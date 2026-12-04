# Fret Lab

**CIS 5810 · Group 26 · Amiel Shah, Sachith Mankala and Will Sanz**

We built Fret to read a guitar chord from video and turn it into a chord sheet you can edit. The studio opens with five selectable fingerings, a recorded guitarist and the model's real prediction. The audience game comes at the end. [Public demo](https://guitar-chord-tab-creator.vercel.app/) · [Audience game](https://guitar-chord-tab-creator.vercel.app/#challenge) · [Project evidence](https://guitar-chord-tab-creator.vercel.app/research.html)

## December 6 demo and December 10 report

| File | Use |
| --- | --- |
| [Group26_Final_Project_Report.pdf](Group26_Final_Project_Report.pdf) | Final report with the pipeline, baselines, measured iterations, independent tests, team roles and lessons. |
| [Slide PDF](Group26_Demo_Slides.pdf) and [editable PowerPoint](Group26_Demo_Slides.pptx) | Six offline slides and notes for the three speakers. |
| [Fret_Demo_Backup.mp4](Fret_Demo_Backup.mp4) | A 72-second narrated walkthrough with the actual studio, an honest miss, results and an embedded caption track. |
| [Fret_Demo_Captions.vtt](Fret_Demo_Captions.vtt) and [Fret_Demo_Transcript.txt](Fret_Demo_Transcript.txt) | Captions and a plain-text version of the narration. |
| [Demo_speaking_guide.md](Demo_speaking_guide.md) | Five-minute presentation, three speaking parts and timestamps for the video fallback. |
| Group26_Project_Code.zip | Source, trained browser model, runnable offline site, notebooks, experiment receipts and reproducible test protocol. |

- **Sunday, Dec. 6 · noon–5 p.m. ET · Amy Gutmann Hall.** All three of us attend in person and speak. Bring a laptop, test Zoom screen sharing and computer audio, and keep the slide PDF, offline site and backup MP4 handy. The opening is at 12:50 p.m., division demos at 1:20, finalists are announced during the 2:40 break, the final round starts at 3:00 and voting starts at 4:30. Present for five minutes in the six-minute division slot. Finalists have eight minutes including questions. [Ed event announcement](https://edstem.org/us/courses/102667/discussion/8536152) · [In-person guidance](https://edstem.org/us/courses/102667/discussion/8443624)
- **Our live sequence.** Start with E major, move to G, show which region the model read, then correct and export a tab. End with an A minor audience vote. The E teaching clip illustrates a training example. During the division round, each teammate evaluates the other groups in our division and asks at least one question. In the final round, each of us submits the award-voting form. [Live studio](https://guitar-chord-tab-creator.vercel.app/#live-studio) · [A minor round](https://guitar-chord-tab-creator.vercel.app/?take=take-05#challenge)
- **Thursday, Dec. 10 · Gradescope.** Upload the PDF report and include the demo video, project code, slides and supporting material using the assignment's submission fields. The same captioned MP4 serves as the live backup and the final submission video. [Report deadline clarification](https://edstem.org/us/courses/102667/discussion/8573373) · [Video clarification](https://edstem.org/us/courses/102667/discussion/8584698)

## Run the site offline

Unzip Group26_Project_Code.zip and open a terminal in the extracted directory. The compiled site includes the model, browser runtime, fonts, studio recordings and all five game rounds.

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory dist
```

Open http://127.0.0.1:8000 in a current browser. To run a saved example through actual inference, select a file such as `web/demo-media/take-05.mp4` under **Try your own video**, choose **Right half**, then **Create tabs**. Change a chord using the menu on the resulting timeline and download the text tab. The editor also supports **Bm (manual entry)** and marks the correction as reviewed in the export.

For a fresh build from the included source, use Node 22 in that same directory.

```sh
npm ci
npm test
npm run build
```

## Training and evaluation

Six completed MobileNetV2 fits ran on hosted Colab T4 GPUs. The website reference recognized 5/18 holds on the two-player development set and 15/27 on the older development benchmark. The staged recipe recognized 4/18 under two seeds. The report describes these experiments and their limitations. [Executed training notebook](https://colab.research.google.com/drive/17OUYlINu-ipzFdKPW9vPh4FjIqCKGA5z) · [Recorded-clip notebook](https://colab.research.google.com/drive/1JYsV2WlCwC1_mbaeGSAVNpDY5ZiugMau)

To add B minor, we trained the same MobileNetV2 for two more 18-epoch runs on a hosted Colab T4. Starting from our earlier guitar-trained weights recognized 7/21 development holds. Adding published fretboard photos recognized 6/21. Each fit selected epoch three. The first recipe advanced under the registered selection rule. The expanded training package includes 1,041 images from Anand, Menta and Cortez and 34 B minor photographs from dduka. [Ten-chord Colab notebook](https://colab.research.google.com/drive/1essIDBlS23Lwjd4UjdnH9IO8opiKE1aB) · [Published study](https://hackmd.io/1B1YNwtLSUOeyzHfWY8yQw) · [Fretboard images](https://www.kaggle.com/datasets/jasraj312/guitar-chords-fretboard-crop-dataset-5-classes) · [B minor source](https://huggingface.co/datasets/dduka/guitar-chords)

The full test used three additional instructors who each formed every chord twice. Each hold counted once, including unknown predictions.

| Frozen test | Ten-chord candidate | Existing website | Correct holds needed for 75% |
| --- | ---: | ---: | ---: |
| Original nine chords | 13/54 (24.1%) | 18/54 (33.3%) | 41/54 |
| B minor | 2/6 | 0/6 | Included in the ten-chord result |
| All ten chords | **15/60 (25.0%)** | **18/60 (30.0%)** | **45/60** |

The candidate gained two B minor holds and lost five correct calls on the original nine. A final Colab fit kept the guitar-trained features, added 301 training images and retrained the classifier on 2,582 images with four views each. It selected the strongest penalty on 48 development holds (16 correct). A separate confirmation set contained 30 performances by three additional guitarists. This classifier and the website each recognized **12/30 (40%)**, including **0/3 on B minor**. Reaching 75% required 23/30. The website serves its nine-chord model. [First full test](https://github.com/Will-Sanz/guitar-chord-tab-creator/tree/main/results/award_test_2026_12_03) · [30-hold confirmation and reproduction](https://github.com/Will-Sanz/guitar-chord-tab-creator/tree/main/results/award_confirmation_2026_12_03) · [Final Colab notebook](https://colab.research.google.com/drive/134KP090bgo3cD4gVhF9btAXZoNKoP5lk)

For the five-chord studio, we fine-tuned the same MobileNetV2 on C, D, E, Em and G. A wider crop around the nut and first frets plus per-image brightness centering gave the best validation result of the four recipes. On 30 fresh performances, that model got **18/30 (60%)** and the website got **16/30 (53.3%)**. The candidate named one of the five on **5/9** unsupported performances. The website did that **0/9** times. [Five-chord training notebook](https://colab.research.google.com/drive/1IkoLDvAqlWVu6gqHzhbcTXyWyu_4mjPS) · [Five-chord model and receipts](https://drive.google.com/file/d/1DSmpmlW967KPRv9FBlJjkrwlKM3ifHUu/view)

We grew the fitting set to 1,371 examples and taught the model to recognize A, Am, Dm and F as separate lookalikes during training. On a different group of 30 performances, the selected model got **13/30 (43.3%)** and the website got **12/30 (40%)**. Each model called **4/9** unsupported performances one of the five. The expanded model missed all six Em holds. [Expanded Colab notebook](https://colab.research.google.com/drive/1_qZj6RQ3RRZwiATxkQY1nF0cZzNwWClH) · [Expanded model and receipts](https://drive.google.com/file/d/1lAq7b7U9WbdWgDSBycEjTXSD9EJ36TH1/view)

We held the camera constant across similar E, Em and Am shapes during training. Compared with mixed-camera examples, the model improved from **6/18 to 8/18** development holds. On the next three guitarists, it got **9/15** against **10/15** for the website. On twelve repeat holds the candidate got **5/12** and the website got **6/12**. The website gave one of the five names to **1/9** unsupported holds and the candidate to **4/9**. [Matched-camera Colab evaluation](https://colab.research.google.com/drive/1_qZj6RQ3RRZwiATxkQY1nF0cZzNwWClH#scrollTo=jRourRXbkPFO)

We trained two more recipes and locked both models before opening the same final 30-hold test. One trained on tight hand and wide fretboard crops, keeping a single wide crop in the browser. The other added 390 frame pairs from six guitarists, giving us 1,734 fitting examples. We retired the first two five-chord tests from independent evaluation for that second recipe. Those earlier scores describe the earlier models. [Paired-crop fit](https://colab.research.google.com/drive/1_qZj6RQ3RRZwiATxkQY1nF0cZzNwWClH#scrollTo=yW2dw5GPlNJf) · [Broader guitarist fit](https://colab.research.google.com/drive/1_qZj6RQ3RRZwiATxkQY1nF0cZzNwWClH#scrollTo=E3Ur6d43n7YM)

| Model | Correct target holds | Unsupported holds named as a target |
| --- | ---: | ---: |
| Website | 14/30 (46.7%) | 4/9 |
| Paired crops | 20/30 (66.7%) | 3/9 |
| Six more guitarists | **22/30 (73.3%)** | **4/9** |

The strongest candidate gained eight correct calls over the website on the same footage, including four E minor holds. It needed one more correct call to clear the 75% target. Demo Day uses the nine-chord website model. The backup video shows the original five-chord experiment, and the report and slides carry the latest results. [Executed joint evaluation](https://colab.research.google.com/drive/1_qZj6RQ3RRZwiATxkQY1nF0cZzNwWClH#scrollTo=JeuoRQ1GooKD) · [Rerun the broader training notebook](https://colab.research.google.com/drive/11CnNDQP8wSmzmv5UcR5fgKqMXACQI_fw)

The source ZIP includes the website model and the 73.3% candidate's exact ONNX export. Colab can rebuild the earlier research checkpoints from the private fitting archives. [Strongest candidate and training receipts](https://drive.google.com/file/d/15eO7Wxaoq1GuRBw-xkpoB8MiUb_5shhZ/view) · [Final evaluation receipts](https://drive.google.com/file/d/13E0p_rGxiYNUvAYlAuRPzri_2t_OTAu5/view)

The code archive contains the training recipes, selection rule, selected head, full-test recording IDs, camera regions and checksums in `colab/` and `results/`. The team keeps source lesson footage and evaluation pixels private. The final notebook fits on training images, selects on development performances and opens the separate confirmation package after saving the chosen weights. [Project repository](https://github.com/Will-Sanz/guitar-chord-tab-creator) · [Penn training folder](https://drive.google.com/drive/folders/1ydHsjrZUvPa-CQIztyYW2laQOkzUOVWu)

To rebuild the report and presenter notes from the saved score files, run `python3 deliverables/build_report.py` from the repository root with Pillow, ReportLab, pypdf and FFmpeg installed. A scored second cohort can be included with `--confirmation results/award_confirmation_2026_12_03`. Then run `node deliverables/build_slides.mjs` in the Codex document runtime to regenerate the offline slide PDF and editable presentation source.
