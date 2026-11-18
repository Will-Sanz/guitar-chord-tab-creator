# Uploaded video → synchronized guitar tabs

**Updated November 18, 2026:** [Complete research history](report/RESEARCH_LOG.md) · [Website research page](https://guitar-chord-tab-creator.vercel.app/research.html). Website control **15/27 (55.6%)**; strongest unreleased image model **17/27 (63.0%)**, on the same exposed balanced nine-chord development set. No later candidate qualified for deployment. The November 9 report/PDF and original history snapshots remain dated archives.


The static browser build can be hosted on Vercel with `npm ci && npm run build`; see [hosting and verification](HOSTING.md). It runs the retained image model plus the F-only route for all nine chords on the viewer's computer and keeps videos in the browser. The Python setup below remains available for the stronger historical C/G/D baseline and local eight-chord comparison.

The website accepts a video, lets you select the fretting-hand region, analyzes it, and follows the estimated chord timeline during playback and seeking. The original browser video/audio is preserved. Correct any segment's chord, download its timed six-string `.txt` arrangement, or print/save the chord sheet as PDF. In the optional local Python server, the server deletes the uploaded media after processing; derived results remain in ignored `scratch/web_uploads` and old job folders are cleaned after 24 hours on startup.

The experimental eight-class profile recognizes **G C D A E Em Am Dm** and supports corrections/export for all eight. It uses model 7, retained after the final comparison; the later model 8 is rejected. Model 7 gets 14/16 short teaching windows on the new Marty source but 9/16 on Good Guitarist, and regresses on the old C/G/D audit. These small, correlated checks do not establish arbitrary-video accuracy. See [current status and all failures](PROJECT_STATUS.md). The stronger C/G/D baseline remains available with `--model hybrid` and remains the command-line default.

The public browser build supports **G C D A E Em Am Dm F**, keeps uploads on the viewer’s computer, and uses no audio for recognition. The eight-class descriptions and commands below refer to the optional historical Python server.

## Start on this prepared computer

From the repository root:

```sh
.web-venv/bin/python -B web_app.py --model eight
```

Open **http://127.0.0.1:5810**. Choose an MP4/H.264 file that the browser can play, up to 256 MB and ten minutes. Pause on a clear frame, select the fretting hand and nearby neck, then create tabs. Keep the hand in that region throughout the clip. The model samples at 5 Hz and requires two agreeing observations for a stable chord, backdating a confirmed change to its first observation. Missing hands clear the chord immediately. This is offline processing; tab display follows playback after analysis completes.

## Fresh GitHub checkout

Use a separate Python environment (tested model inference currently uses Python 3.10 on macOS arm64). The older base application uses its own Python 3.12 environment. Install the web dependencies without changing either existing environment:

```sh
python3.10 -m venv .web-venv
.web-venv/bin/python -m pip install -r requirements-web.txt
.web-venv/bin/python -B scripts/prepare_web_models.py
.web-venv/bin/python -B web_app.py --model eight
```

The setup helper restores and verifies Google's landmark asset and two OpenMMLab ONNX assets for the optional C/G/D baseline. Both the retained eight-class checkpoint and frozen three-chord head are tracked in Git. No training-media download is needed for inference. Internet is needed only for setup; analysis stays on the computer. A clean checkout and new environment are verified on macOS arm64; other operating systems still need verification.

## Scope and hosting

This section describes the optional **local Python website**, with its source in GitHub. The public browser build is available at https://guitar-chord-tab-creator.vercel.app. The Python/PyTorch/ONNX/LiteRT model cannot run in the Sites plugin's JavaScript Worker runtime; public hosting needs a Python-capable server. The application deliberately binds only to loopback and checks origin/host; do not expose this demonstration server directly to the internet.

The export is a **timed reference open-chord arrangement**, standard tuning/no capo, suitable for following the chord changes. It does not transcribe individual strums, melodic notes, exact played voicings or hidden/muted-string contacts. Unknown regions are marked `?`. Review estimates and corrections before sharing. Shifting a hand shape up the neck can change its pitch without changing relative finger relationships.

## Verification and iteration policy

`python -B -m unittest discover -s tests -p test_upload_tabs.py -v` checks upload→analysis→poll→correction→export, invalid input/origin rejection, temporal segmentation, all eight tab shapes and decoded video timing. A real supplied G/C/D montage exercises the actual model and browser. Known-input media proves integration, not unseen-player accuracy. Original audio remains in the browser's chosen video; no audio enters classification.

The eight-class profile also passes an actual browser upload of a supplied Em clip, hand-region selection, playback/seeking, two explicit corrections and text download/read-back. The [saved view](results/upload_site_2026_11_09/eight-chord-site.png) and [example export](results/upload_site_2026_11_09/reviewed_em_example.txt) show the **reviewed output**, not raw model accuracy. Original model segments are retained in the verification receipt.

Only fitted changes to the model count as model iterations for this handoff. Website, export, smoothing, source exclusion, data audits and timing checks are engineering work, not extra model iterations. Historical report tabs remain an archive, not a claim that every tab is a model change.
