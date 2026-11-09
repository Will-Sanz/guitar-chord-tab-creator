# Production hosting and report verification

Production: **https://guitar-chord-tab-creator.vercel.app**. Deployment `dpl_EKJoJWeosmFJB4jqFRMwrUWFA36q`, target production, Vercel team `will-sanzs-projects`, project `guitar-chord-tab-creator`. Source/build commit: `3f1db71f4308bdb386e6dfd5828d8e647f96cc33`. This is the existing model 7 converted to ONNX, not a training iteration.

## Observed browser flow

A real 2.266667-second `Em_strum3.mp4` clip was chosen on the public production domain in the desktop in-app browser. Hand-region selection, local browser analysis, rendered sections, seeking, playback, chord correction and text download all completed. Playback advanced from 0.821333 seconds to the end. The UI reported 1.7 seconds of processing, excluding model download. No console errors or warnings were captured for the flow. This is one functional fixture, not a throughput or accuracy benchmark.

**The raw estimates were wrong:** unknown from 0-0.8 seconds, E from 0.8-1.6, then unknown through the end. All three sections were explicitly corrected to Em. `raw-browser-timeline.json` preserves those raw labels; `reviewed-em-tabs.txt` preserves the actual downloaded text and marks reviewed sections. Browser decode/seek sampling and small region/color differences can change decisions relative to earlier Python fixtures. No raw recognition success is claimed here.

![Production site after three manual chord corrections](production-reviewed.png)

## Independent checks

- All eight public interface/model/runtime assets returned HTTP 200 without a Vercel account. `http-verification.json` records their byte counts and SHA256 hashes; the interface and model match the tested build. The exported ONNX file SHA256 is `26cdda44060e908a436c5dd7c3d8c1820c0f61371f0cec213a25e0483a92407c`.
- Torch/ONNX validation checks three fixed inputs, including a real clip crop; maximum absolute logit difference is 0.0000248. Browser pixel/tensor preprocessing matches six Pillow fixtures exactly. Four Node checks and all four Python upload tests pass locally.
- GitHub's [Hosted site](https://github.com/Will-Sanz/guitar-chord-tab-creator/actions/runs/42687074770), [Eight-chord checks](https://github.com/Will-Sanz/guitar-chord-tab-creator/actions/runs/42687074140), and [Tests](https://github.com/Will-Sanz/guitar-chord-tab-creator/actions/runs/42687074271) pass for the deployed commit.
- Only static `dist/` output is deployed. Raw recordings, member contact information, reports, research artifacts and Python environments are excluded from the public output. Video decoding and classification operate in the viewer's browser.

The Vercel connector lacked project-creation permission; the authenticated CLI created the project and deployed the prebuilt production output. The GitHub app connection could not access this private repository. GitHub source and CI are intact, but future pushes need an explicit CLI deployment until the owner grants Git integration access. No access was expanded or billing plan changed.

## Midterm report

The requested native Google Doc was filled in place. The [four-page PDF](../../report/midterm_review_2026_11_09.pdf) and [text backup](../../report/midterm_review_2026_11_09.md) cover the screenshot's requirements and eight selected fitted-model experiments. All four final pages were visually inspected. A text/annotation check confirms the report contains no Vercel link. It includes proposed member responsibilities and AI-assistance disclosure. The reference notes were unchanged; no course submission was made.

Mobile devices, additional browser engines, maximum-size/duration videos and physical transition timing were not tested. The model remains an experimental source-dependent classifier; review musical output before use.
