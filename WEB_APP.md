# Uploaded video → synchronized guitar tabs

The website accepts a video, lets you select the fretting-hand region, analyzes it, and follows the estimated chord timeline during playback and seeking. The original browser video/audio is preserved. Correct any segment's chord, download its timed six-string `.txt` arrangement, or print/save the chord sheet as PDF. The server deletes the uploaded media after processing; derived results remain in ignored `scratch/web_uploads` and old job folders are cleaned after 24 hours on startup.

The reliable starting candidate supports first-position **C/G/D**. All eight requested shapes **G C D A E Em Am Dm** are available for manual corrections and export. Model expansion is evaluated separately in `results/basic_chords_2026_11_09`; a failed fitted model is not automatically made the default.

## Start on this prepared computer

From the repository root:

```sh
PYTHONPATH=scratch/joint_world_direct_20261109/deps \
MPLCONFIGDIR=scratch/joint_contact_20261109/mpl_cache \
VECLIB_MAXIMUM_THREADS=2 \
scratch/joint_contact_20261109/runtime/bin/python -B web_app.py
```

Open **http://127.0.0.1:5810**. Choose an MP4/H.264 file that the browser can play, up to 256 MB and ten minutes. Pause on a clear frame, select the fretting hand and nearby neck, then create tabs. Keep the hand in that region throughout the clip. The model samples at 5 Hz and requires two agreeing observations for a stable chord, backdating a confirmed change to its first observation. Missing hands clear the chord immediately. This is offline processing; tab display follows playback after analysis completes.

## Fresh GitHub checkout

Use a separate Python environment (tested model inference currently uses Python 3.10 on macOS arm64). The older base application uses its own Python 3.12 environment. Install the web dependencies without changing either existing environment:

```sh
python3.10 -m venv .web-venv
.web-venv/bin/python -m pip install -r requirements-web.txt
.web-venv/bin/python -B scripts/prepare_web_models.py
.web-venv/bin/python -B web_app.py
```

The setup helper restores and verifies Google's landmark asset and the two OpenMMLab ONNX assets from pinned public URLs. No training-media download is needed for inference. The frozen three-chord head is tracked in Git. Internet access is required only for dependency/asset setup; analysis itself stays on the computer. Fresh-environment installation on other operating systems still needs verification.

## Scope and hosting

This is a working **local website**, with its source in GitHub. It is not a public internet deployment. The Python/PyTorch/ONNX/LiteRT model cannot run in the Sites plugin's JavaScript Worker runtime; public hosting needs a Python-capable server. The application deliberately binds only to loopback and checks origin/host; do not expose this demonstration server directly to the internet.

The export is a **timed reference open-chord arrangement**, standard tuning/no capo, suitable for following the chord changes. It does not transcribe individual strums, melodic notes, exact played voicings or hidden/muted-string contacts. Unknown regions are marked `?`. Review estimates and corrections before sharing. Shifting a hand shape up the neck can change its pitch without changing relative finger relationships.

## Verification and iteration policy

`python -B -m unittest discover -s tests -p test_upload_tabs.py -v` checks upload→analysis→poll→correction→export, invalid input/origin rejection, temporal segmentation, all eight tab shapes and decoded video timing. A real supplied G/C/D montage exercises the actual model and browser. Known-input media proves integration, not unseen-player accuracy. Original audio remains in the browser's chosen video; no audio enters classification.

Only fitted changes to the model count as model iterations for this handoff. Website, export, smoothing, source exclusion, data audits and timing checks are engineering work, not extra model iterations. Historical report tabs remain an archive, not a claim that every tab is a model change.
