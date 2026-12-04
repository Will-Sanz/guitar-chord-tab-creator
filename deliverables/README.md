# Fret Lab

**CIS 5810 · Group 26 · Amiel Shah, Sachith Mankala and Will Sanz**

Fret turns a marked region of a guitar video into a timed, editable chord sheet. Visitors can also play five recorded guitar challenges and compare their guesses with the model. [Public demo](https://guitar-chord-tab-creator.vercel.app/) · [Start the A minor challenge](https://guitar-chord-tab-creator.vercel.app/?take=take-05#challenge) · [Project evidence](https://guitar-chord-tab-creator.vercel.app/research.html)

## December 6 demo and December 10 report

| File | Use |
| --- | --- |
| [Group26_Final_Project_Report.pdf](Group26_Final_Project_Report.pdf) | Nine-page report with the pipeline, baselines, training iterations, results from both independent studies, team duties and lessons. |
| [Slide PDF](Group26_Demo_Slides.pdf) and [editable PowerPoint](Group26_Demo_Slides.pptx) | Six offline slides and speaker notes for the audience challenge. The team can also edit the [Penn slide deck](https://docs.google.com/presentation/d/1poE-uiTf-Ahvz2PAj8fpUQmRnvq1_5GNuCnnWiKVVOA/edit). |
| [Fret_Demo_Backup.mp4](Fret_Demo_Backup.mp4) | A 102-second narrated walkthrough with original guitar audio, results from both test sets and an embedded caption track. |
| [Fret_Demo_Captions.vtt](Fret_Demo_Captions.vtt) and [Fret_Demo_Transcript.txt](Fret_Demo_Transcript.txt) | Captions and a plain-text version of the narration. |
| [Demo_speaking_guide.md](Demo_speaking_guide.md) | Five-minute presentation, three speaking parts and timestamps for the video fallback. |
| Group26_Project_Code.zip | Source, trained browser model, runnable offline site, notebooks, experiment receipts and reproducible test protocol. |

For a rehearsal, start with Take 05, give the room five seconds to vote, and reveal the A minor prediction. On Take 01, let the audience catch the model calling G major E minor. Switch to the upload workspace, correct the chord, and download the edited tab. The presenter can use the prepared MP4 if screen sharing or audio fails. [Take 05](https://guitar-chord-tab-creator.vercel.app/?take=take-05#challenge) · [Take 01](https://guitar-chord-tab-creator.vercel.app/?take=take-01#challenge)

## Run the site offline

Unzip Group26_Project_Code.zip and open a terminal in the extracted directory. The compiled site includes the model, browser runtime, fonts and all five recordings.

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

The code archive contains the training recipes, selection rule, selected head, full-test recording IDs, camera regions and checksums in `colab/` and `results/`. The team keeps source lesson footage and evaluation pixels private. The final notebook fits on training images, selects on development performances and opens the separate confirmation package after saving the chosen weights. [Project repository](https://github.com/Will-Sanz/guitar-chord-tab-creator) · [Penn training folder](https://drive.google.com/drive/folders/1ydHsjrZUvPa-CQIztyYW2laQOkzUOVWu)

To rebuild the report and presenter notes from the saved score files, run `python3 deliverables/build_report.py` from the repository root with Pillow, ReportLab, pypdf and FFmpeg installed. A scored second cohort can be included with `--confirmation results/award_confirmation_2026_12_03`. Then run `node deliverables/build_slides.mjs` in the Codex document runtime to regenerate the offline slide PDF and editable presentation source.
