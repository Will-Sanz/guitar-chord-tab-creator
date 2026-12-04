# Fret Lab

Fret Lab turns a guitar video into a timed chord sheet with reference fingerings. Pick the fretting-hand region, run the detector, correct any chord on the timeline, and export the tab as plain text. The video is decoded and analyzed in the browser.

[Try Fret Lab](https://guitar-chord-tab-creator.vercel.app/) · [Final report](deliverables/Group26_Final_Project_Report.pdf) · [Demo and submission files](deliverables/README.md)

The browser model uses MobileNetV2 with a separate F-major route. It recognizes **G, C, D, A, E, Em, Am, Dm, and F** and can return **Unknown**. Bm is available as a manual correction. The tab shows reference chord shapes. Accuracy varies with the performer, camera angle, and how clearly the fretting hand is visible.

## Run locally

Use Node.js 22 and a current browser. Python 3 serves the static build.

```sh
npm ci
npm test
npm run build
python3 -m http.server 8000 --bind 127.0.0.1 --directory dist
```

Open [localhost:8000](http://127.0.0.1:8000). To try the upload flow, choose `web/demo-media/take-05.mp4`, select **Right half**, and choose **Create tabs**. Correct a chord and download the result.

## Training and evaluation

The report covers the baseline, measured iterations, and tests on guitarists held out of training. On one fresh 30-hold test, the best five-chord candidate scored **22/30** and the website scored **14/30**. The candidate did not repeat that gain on later cohorts. We kept the nine-chord model for the website.

- `web/` contains the app and shipped ONNX model. `tests/` checks preprocessing, predictions, timing, and export.
- `colab/` contains the training notebooks and Python evaluation code. `results/` contains the scores, protocols, and model provenance. For local Python evaluation, use `requirements-web.txt`.
- Earlier experiment code, proposal files, and reports are available in the [pre-submission snapshot](https://github.com/Will-Sanz/guitar-chord-tab-creator/tree/3a5bea50b4ae806ae2409df993981cf4aafadc06).

## Credits

CIS 5810, Group 26. Amiel Shah, Sachith Mankala, and Will Sanz. See [data and software credits](data/SOURCES.md) for the models, datasets, and demonstration footage. The team used Codex to help draft and generate portions of the code, tests, experiment analysis, and submission materials. The final report describes the use in more detail.
