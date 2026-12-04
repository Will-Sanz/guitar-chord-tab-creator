# Fret Lab

**CIS 5810 · Group 26 · Amiel Shah, Sachith Mankala and Will Sanz**

Fret turns a marked region of a guitar video into a timed, editable chord sheet. Visitors can also play five recorded guitar challenges and compare their guesses with the model. [Public demo](https://guitar-chord-tab-creator.vercel.app/) · [Start the A minor challenge](https://guitar-chord-tab-creator.vercel.app/?take=take-05#challenge) · [Project evidence](https://guitar-chord-tab-creator.vercel.app/research.html)

## December 6 demo and December 10 report

| File | Use |
| --- | --- |
| [Group26_Final_Project_Report.pdf](Group26_Final_Project_Report.pdf) | Project report with the pipeline, baselines, three post-midterm iterations, evaluation, team duties and lessons. |
| [Group26_Demo_Slides.pdf](Group26_Demo_Slides.pdf) | Six offline slides with the audience challenge. The team can edit the [Penn slide deck](https://docs.google.com/presentation/d/1poE-uiTf-Ahvz2PAj8fpUQmRnvq1_5GNuCnnWiKVVOA/edit). |
| [Fret_Demo_Backup.mp4](Fret_Demo_Backup.mp4) | An 84-second narrated walkthrough with original guitar audio and an embedded caption track. |
| [Fret_Demo_Captions.vtt](Fret_Demo_Captions.vtt) and [Fret_Demo_Transcript.txt](Fret_Demo_Transcript.txt) | Captions and a plain-text version of the narration. |
| [Demo_speaking_guide.md](Demo_speaking_guide.md) | Five-minute presentation, three speaking parts and timestamps for the video fallback. |
| Group26_Project_Code.zip | Source, trained browser model, runnable offline site, notebooks, experiment receipts and reproducible test protocol. |

For a rehearsal, start with Take 05, give the room five seconds to vote, and reveal the A minor prediction. On Take 01, let the audience catch the model calling G major E minor. Switch to the upload workspace, correct the chord, and download the edited tab. The presenter can use the prepared MP4 if screen sharing or audio fails. [Take 05](https://guitar-chord-tab-creator.vercel.app/?take=take-05#challenge) · [Take 01](https://guitar-chord-tab-creator.vercel.app/?take=take-01#challenge)

## Run the site offline

Unzip Group26_Project_Code.zip and open a terminal in the extracted directory. The compiled site includes the model, browser runtime, fonts and all five recordings.

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory dist
```

Open http://127.0.0.1:8000 in a current browser. To run a saved example through actual inference, select a file such as `web/demo-media/take-05.mp4` under **Try your own video**, choose **Right half**, then **Create tabs**. Change a chord using the menu on the resulting timeline and download the text tab.

For a fresh build from the included source, use Node 22 in that same directory.

```sh
npm ci
npm test
npm run build
```

## Training and evaluation

Six completed MobileNetV2 fits ran on hosted Colab T4 GPUs. The website reference recognized 5/18 holds on the two-player development set and 15/27 on the older development benchmark. The staged recipe recognized 4/18 under two seeds. The report describes these experiments and their limitations. [Executed training notebook](https://colab.research.google.com/drive/17OUYlINu-ipzFdKPW9vPh4FjIqCKGA5z) · [Recorded-clip notebook](https://colab.research.google.com/drive/1JYsV2WlCwC1_mbaeGSAVNpDY5ZiugMau)

The ten-chord extension adds B minor. It starts from the project's guitar-trained MobileNetV2 and compares two training recipes on 21 development holds. The expanded package includes 1,041 published training images from Anand, Menta and Cortez and training-split B minor photographs from dduka. The new full test contains 60 separate holds, two of each chord from each of three additional guitarists. The benchmark counts one decision per hold. Its 75% threshold is 45 correct. At packaging time the new Colab run awaited authorization and the independent score was pending. [Ten-chord Colab notebook](https://colab.research.google.com/drive/1essIDBlS23Lwjd4UjdnH9IO8opiKE1aB) · [Published five-chord study](https://hackmd.io/1B1YNwtLSUOeyzHfWY8yQw) · [Fretboard training images](https://www.kaggle.com/datasets/jasraj312/guitar-chords-fretboard-crop-dataset-5-classes) · [B minor source](https://huggingface.co/datasets/dduka/guitar-chords)

The code archive contains the training recipes, selection rule, full-test recording IDs, camera regions and checksums in `colab/` and `results/`. The team keeps source lesson footage and evaluation pixels private. The hosted training notebook uses only train and development images. The private project history preserves earlier checkpoints and detailed results. [Project repository](https://github.com/Will-Sanz/guitar-chord-tab-creator) · [Penn training folder](https://drive.google.com/drive/folders/1ydHsjrZUvPa-CQIztyYW2laQOkzUOVWu)
