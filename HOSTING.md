# Browser deployment

**Updated November 18, 2026:** [Complete research history](report/RESEARCH_LOG.md) · [Website research page](https://guitar-chord-tab-creator.vercel.app/research.html). Website control **15/27 (55.6%)**; strongest unreleased image model **17/27 (63.0%)**, on the same exposed balanced nine-chord development set. No later candidate qualified for deployment. The November 9 report/PDF and original history snapshots remain dated archives.


**Production:** https://guitar-chord-tab-creator.vercel.app · [Nine-chord deployment and live F check](results/ta_edges_2026_11_11/deployment.json) · [Original upload/playback/export check](results/vercel_site_2026_11_09/README.md)

The Vercel build publishes only `dist/`: the interface, retained model 7 plus its
F-only route exported to ONNX, and pinned ONNX Runtime Web assets. The hosted
vocabulary is G C D A E Em Am Dm F. Videos stay in the browser. No Python server,
database, account, or video storage service is required. The local Python
interface retains its historical eight-chord and C/G/D profiles independently.

The November 11 export uses `scripts/export_nine_browser_model.py`; see
[experiment, routing, and parity evidence](results/ta_edges_2026_11_11/README.md).
`web/model.json` pins the current ten-output artifact (nine chords plus unknown) and its
original eight-chord checkpoint and F detector hashes. All 3,157 cached decisions
are checked against the NumPy route and native Torch before promotion. F uses a
barre reference shape; its routed score is categorical, not calibrated confidence.
The export instructions and measurements below describe the original November 9
eight-chord export and remain historical reproduction information.

```sh
npm ci
npm test
npm run build
python3 -m http.server 5811 --directory dist --bind 127.0.0.1
```

Open http://127.0.0.1:5811, choose a browser-playable video, select the hand/neck region, and create tabs. Inference starts on demand after downloading approximately 20 MB of model/runtime assets. A current desktop browser with WebAssembly SIMD and H.264 playback is recommended. Processing time depends on the viewer's hardware; 256 MB, 10 minutes and 16 megapixels/frame are limits, not a promise of tested maximum-size performance.

`vercel.json` selects `npm ci`, `npm run build`, framework `null`, and output `dist`. Node 22 is selected in `package.json` and checked in CI. Build output is an explicit allowlist: source recordings, raw research reports, email addresses, Python checkpoints and ignored scratch data are not published. The curated research summary is explicitly included.

The current Vercel GitHub connection cannot access this private repository. Source changes are pushed to GitHub; deployment uses a local production build of that checkout, with the existing authenticated Vercel CLI:

The successful deployment used CLI **65.14.0**. Use that version for these commands; the previously installed 44.6.4 cannot upload to the current deployment endpoint. A temporary invocation is `npm exec --yes --package=vercel@65.14.0 -- vercel ...`, which leaves the global installation unchanged.

```sh
vercel link --project guitar-chord-tab-creator --scope will-sanzs-projects --yes
vercel project inspect guitar-chord-tab-creator --scope will-sanzs-projects
vercel build --prod --yes --scope will-sanzs-projects
vercel deploy --prebuilt --prod --scope will-sanzs-projects
```

Verify the team/project and commit before deploying. Vercel's generated `.vercel/` files remain ignored. Git pushes alone do not publish this site until the owner grants the Vercel GitHub app access to the repository; that additional access was not required or granted for this deployment.

## Same model, new runtime

`web/model.json` pins the original checkpoint SHA256, exported ONNX SHA256, class order and conversion receipt. This is deployment work, not a training iteration. The model export was checked with ONNX validation and Torch/ONNX CPU logits on a zero input, seeded input and real video crop; maximum absolute logit difference was 0.0000248. Exact browser preprocessing matches six Pillow pixel/tensor fixtures covering square/non-square upsampling and downsampling.

To regenerate the ONNX artifact, use the existing model environment and a task-local `onnx==1.19.1` exporter installation; run `scripts/export_browser_model.py` from the repository root. ONNX Runtime CPU 1.23.2 verifies the result. Regeneration requires the pinned checkpoint and the optional local Em clip; do not refit or modify historical checkpoints/code. The normal static build needs only Node, the committed ONNX file and the lockfile.

Browser seek/decode sampling uses a 0.2-second timeline, whereas the Python decoder follows decoded-frame timestamps. Browser video color conversion can also differ. Model-logit and preprocessing parity are not a new browser accuracy benchmark. The existing 0.4 cutoff, two-sample confirmation, immediate unknown clearing, reference fingerings and manual review remain. See [accuracy and limits](PROJECT_STATUS.md).

The hosted export writes each estimated section as a six-string reference shape with its start/end time; reviewed sections are marked. This is readable chord tablature, without measured strum/rhythm transcription. The Python exporter retains its compact multi-column arrangement.

## Verification

`npm test` checks pixel/tensor fixtures, every output class, low-confidence rejection, timeline confirmation/clearing/coverage, and validated export. The separate hosted-site GitHub workflow runs those tests and the production build. Existing Python upload checks still exercise HTTP processing and correction/export. Browser end-to-end evidence is recorded separately after deployment; corrected clips are never counted as raw model successes.

No maximum-duration stress test, mobile-device test or multi-browser accuracy study is claimed.

The public `/research.html` page is a curated research summary and complete evidence index; linked GitHub evidence requires repository access. Raw research media and private reports are not copied into the public build. Regenerate this page and `report/RESEARCH_LOG.md` together with `python3 scripts/build_research.py` before `npm run build`. Recognition model files are unchanged by this documentation update.
