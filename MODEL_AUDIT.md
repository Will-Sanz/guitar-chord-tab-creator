# Full model and pipeline audit

November 1, 2026. **What this repo does:** a local Python prototype compares a
manual guitar-hand crop with stored labeled image descriptors, then exports a
video, chord timeline and reference fingerings. It also contains separate hand
landmark, feature and audio experiments. It does not infer exact played tabs.
Expected load is one person processing short local videos, not a shared web
service or production streaming system.

## Conclusion

**The V5/V7 scores are calculated correctly. The main failure is the visual
representation and the independence of its examples.** The model compares coarse
whole-crop intensity and edge patterns. Its feature distances group this dataset
more reliably by instructor/source appearance than by chord. Adjacent frames
from one held shape then supply repeated nearest-neighbor votes.

This is supported by controlled diagnostics, not merely inferred from one bad
score. The four implementation bugs fixed below are real, but do not explain
the V5-to-V7 regression. Repairs leave the fixed benchmark results unchanged.

## What works

- Video decoding, fixed crop extraction, feature dimensions, label indexing,
  Euclidean distance, vote tie handling, CSV/timeline export and reference-tab
  order passed their tests. Inference rejects existing output directories;
  model loading uses `allow_pickle=False` and validates dimensions/classes.
- Source hashes, instructor/source split checks and exact decoded cross-split
  duplicate checks work. Independent reviews verified all old V5 rows/features
  remain unchanged in V7 and reproduced all four before/after comparisons.
- The tutorial-only export contains no Will validation features. Its montage is
  a runtime example with visible mistakes, not another accuracy estimate.
- Missing landmark detections count as errors; the C-empty training detector
  was not fit as an incomplete classifier. Invalid Phil data is marked invalid,
  retained for audit and excluded from comparison/model selection.
- Synthetic and included isolated-note tuning tests pass. That audio tool remains
  separate from the visual model; it does not validate visual chord labels or
  solve the video classifier.
- After the repairs, **50 unit/integration tests pass**. The diagnostic replay
  matches every saved prediction, distance and margin exactly, and an independent
  reviewer checked fold boundaries, class support and arithmetic.

## Diagnostic evidence

The first four checks below use only the 108 existing training frames. No new
instructor/test material is opened. Whole-source and whole-instructor checks fit
only on the remaining groups, with every chord still present. Pooled results
predict each row once; they do not average multiclass scores over monoclass folds.

| Check | Correct | Meaning |
| --- | ---: | --- |
| Query training examples including themselves | 108/108 | Plumbing only |
| Remove just the queried frame | 108/108 | Adjacent frames of the same hold remain |
| Remove the whole original source recording | 7/108 (6.5%) | Transfer fails despite retained same-instructor examples |
| Remove the whole instructor | 31/108 (28.7%) | Transfer remains poor across three known instructors |

All **324 neighbor slots** in the single-frame exclusion check come from the
same original held interval as the query. Exact feature duplicates are not
needed: nearby frames are already similar enough to make that check perfect.
For **102/108 queries**, a wrong chord from the same instructor is closer than
a correct chord from another instructor. View, guitar, lighting and framing
vary together, so this proves source-linked clustering without isolating one
physical cue as the sole cause.

The combined distance is the sum of squared distances in two normalized blocks:
256 intensity values and 256 edge-density values. For **all 13 G errors** in
both V5 and V7, the intensity distance favors a wrong C example while the edge
distance favors a correct G example; the sum still favors C. Zeroing intensity
raises V7 G recall to 11/13, but C recall becomes 0/13. Edge-only gets 19/40 on V5
and 13/40 on V7 and is not a useful three-class replacement. C/D errors show the
opposite conflict in many cases, so globally increasing one weight is not an
established solution.

The Justin addition's numerical mechanism is also verified: 84/120 development
neighbor slots become Justin C/G examples; his D examples enter none. Seven C
errors are fixed, but all 14 correct D frames become errors. Median nearest
distance decreases while accuracy falls from 42.5% to 25%. A lower distance or
unanimous nearby-frame vote is therefore not calibrated chord confidence.

A predeclared hand/neck-band versus peripheral-context mask test was
**inconclusive**. Both conditions collapse to constant-label predictions. The
rectangular masks have source-dependent footprints, alter normalization and
introduce artificial edges; Tony has no clean removable peripheral strip. This
does not prove that room background alone caused the errors, nor cleanly measure
skin versus background. The failed intervention is retained without tuning it.

Full procedure, inputs, pooled predictions, neighborhoods, distance terms,
independent review and replay proof are in
[results/model_audit_diagnostics](results/model_audit_diagnostics/README.md).

## Must fix before claiming a useful final recognizer

1. **Image similarity does not reliably represent the chord**
   ([core.py:98](core.py#L98), [online_experiment.py:147](online_experiment.py#L147)).
   - **What this is:** the current model is fixed 3-NN over whole-crop appearance,
     not a trained guitar-aware feature encoder or fingertip/string model.
   - **Problem:** source-linked clustering and the G distance conflict above
     explain why adding correctly labeled data can make results worse. The
     documented fixed-framing shortcut is now being used across different views.
   - **Fix:** first test whether a small set of independently checked finger/
     fretboard-relative annotations can separate the intended chords across
     sources. Use that feasibility result to choose localization/geometry or a
     learned representation; compare it on fixed data with per-class controls.
     Do not tune a feature-weight grid on the same 40 frames as a substitute.
   - **If skipped:** additional appearances can displace useful neighbors without
     learning chord identity, as V7 already demonstrates.

2. **Many frames are only nine held shapes, with chord/source confounding**
   ([protocol_v7.json](data/online_pilot/protocol_v7.json), [core.py:50](core.py#L50)).
   - **What this is:** each of three training instructors supplies one selected
     hold per chord, sampled 12 times. Six source files contain only one chord;
     Tony's one file covers all three, but still contributes one interval each.
   - **Problem:** frame exclusion looks perfect while independent source checks
     fail. The Will development benchmark has one guitarist, three original
     files and repeated strums; it has also been used repeatedly for decisions.
   - **Fix:** acquire examples where all C/G/D occur in one continuous camera/
     lighting setup, with multiple releases and independently reformed holds.
     Group clips by original source and instructor before splitting. Reserve
     genuinely new instructors for final evaluation. Cap or group contributions
     by held example, and measure whether three votes come from three holds.
   - **If skipped:** more adjacent frames create an impression of data volume
     and confidence without enough independent evidence to assess the product.

These are model/data design issues. The old 42.5% reference is better than V7,
but still has G recall 0 and is not ready as a reliable final recognizer.

## Must-fix software findings resolved during this audit

The cases below were reproduced before repairs. Their regression tests now pass.
Repairs are in commit
[`5d87e17`](https://github.com/Will-Sanz/guitar-chord-tab-creator/commit/5d87e17).

3. **Flat colored video was accepted as chord evidence — fixed**
   ([predict.py:62](predict.py#L62)).
   - **What this is:** the runtime rejects crops with too little image variation.
   - **Problem:** variation was measured across BGR channels as well as pixels.
     A uniform red image had high channel variation despite zero spatial detail;
     the actual default model returned Em for every frame in a reproduced case.
   - **Fix:** measure spatial grayscale variation. A video-level test checks
     colored-flat rejection and a contrasting spatially structured positive case.
   - **If skipped:** flat walls/color screens can yield accepted chord labels.

4. **Legacy image feature caches survived changed inputs — fixed**
   ([experiment.py:40](experiment.py#L40)).
   - **What this is:** a saved cache avoids repeating MediaPipe extraction.
   - **Problem:** its identity covered manifest rows but ignored actual image,
     hand-model and feature-code bytes. Changing a PNG at the same path silently
     reused old features; model/extractor changes had the same exposure.
   - **Fix:** fingerprint those bytes and canonical row metadata. Legacy or
     changed caches explicitly require `--refresh`; tests verify rejection
     before extraction, output writes or model creation.
   - **If skipped:** apparent experiments can silently evaluate old features.
     This affected the legacy cache path, not fresh V5/V7 extraction.

5. **Perfect progressions could receive false recording-level failure — fixed**
   ([online_experiment.py:168](online_experiment.py#L168)).
   - **What this is:** a whole-recording majority was compared to one truth.
   - **Problem:** the first chord was silently treated as the truth for a source
     that could contain several chords. A perfectly predicted G/C/D sequence
     produced 100% frame accuracy but 0% recording-majority accuracy.
   - **Fix:** preserve frame metrics and explicitly mark recording-majority
     accuracy unavailable for mixed-label sources; report all truth labels.
     Single-chord result schema/numbers remain exactly unchanged.
   - **If skipped:** future progression evaluations give misleading summaries.

6. **Hash-invalid downloads became final files and poisoned retries — fixed**
   ([online_experiment.py:86](online_experiment.py#L86)).
   - **What this is:** downloads are pinned to known source SHA256 values.
   - **Problem:** a partial was promoted before its hash was checked. Invalid
     bytes remained under the final name, and the next run skipped downloading.
   - **Fix:** use a unique partial, check its hash before promotion and clean
     failures. Tests cover failed acquisition followed by a valid retry, and
     preservation of an existing corrupt/user file without downloading over it.
   - **If skipped:** one bad response prevents recovery through a normal retry.

## Should fix: reproducibility safeguard completed

7. **Git line-ending conversion changed hashed audit files — fixed**
   ([.gitattributes](.gitattributes)).
   - **What this is:** frozen review ledgers include hashes of exact CSV bytes.
   - **Problem:** the general LF conversion rule changed CRLF ledger content in
     Git, so a fresh checkout would disagree with its recorded hash.
   - **Fix:** preserve byte-hashed research CSVs explicitly and verify their
     staged blobs against recorded hashes. Existing legacy CSV formats were
     restored; no records were changed. Source media/frame audits and full raw
     metadata remain ignored, with curated provenance and derived evidence saved.
   - **If skipped:** source-verification evidence fails after checkout even
     though its visible rows look unchanged.

## Known limits and model identities

- The default `models/recorded.npz` is the older five-chord matched-recording
  prototype. The V5 tutorial reference is
  `results/online_transfer_demo/tutorial_edges.npz` (G/C/D, 72 rows); V7's 108-row
  checkpoint is explicitly rejected. These are documented different models,
  not an accidental class-index swap. Choose a model explicitly for a demo.
- Neighbor agreement is not calibrated confidence. Unsupported nonflat scenes
  or chords may still receive a supported label. The colored-flat repair does
  not implement general out-of-distribution recognition.
- Reference fingerings are stored examples, not recovered played notes. Silent
  Justin streams support intended diagram labels, not acoustic tuning/voicing.
  Human verification of actual labels/contacts remains incomplete.
- Existing detector experiments miss many occluded fretting hands, including an
  entire training class in V5. Pretrained ImageNet features and tested HOG/warp
  variants were rejected; that is not proof that all pose/geometry/learning
  methods are unsuitable.

## Concrete next work, in order

1. **Verify the target is observable.** Review representative G/C/D views with
   a guitarist. Mark visible fingertip/string/fret relationships and ambiguous
   or occluded contacts; make no exact-voicing promise from hidden fingers.
2. **Break source/chord shortcuts.** Prefer one uninterrupted C/G/D lesson or
   progression with repeated reformed holds, constant camera/guitar/lighting,
   plus several independent instructors. The previously catalogued Tom Godfrey
   lesson is a lead, not already admitted/verified data. Keep MB reserved.
3. **One fixed-data representation test.** Use the visibility annotations to
   justify a hand/fretboard-relative representation. Compare against V5/V7,
   constant/background controls, every class and source/instructor exclusions.
   An edge-only score increase that loses C is not a successful replacement.
4. **Then product handling.** On an agreed recording condition, measure unknown
   coverage and a labeled continuous progression. Keep the midterm/final
   iteration ledger and model-selection decision explicit.

## Commit, verification and reproduction record

- [`c1cc0df`](https://github.com/Will-Sanz/guitar-chord-tab-creator/commit/c1cc0df)
  checkpoints the completed source-separated experiments, model snapshots and TA
  material. It was pushed to `main`; its GitHub Tests run passed.
- `5d87e17` contains the four bounded software repairs, tests and byte-preservation
  cleanup. No feature extractor, k-NN distance, training labels or selected model
  was changed by these repairs. Its [GitHub Tests run](https://github.com/Will-Sanz/guitar-chord-tab-creator/actions/runs/41344946247)
  passed as well as the local suite.
- `results/model_audit_diagnostics/software_tests.txt` records 50 passing tests.
  `post_fix_replay.json` confirms exact numerical equality of the original audit
  and its post-repair rerun. `audit_review.json` records independent verification
  of every held-out fold and distance-margin calculation.
- Historical V5/V7 proof scripts intentionally pin entire code files. To run
  those exact historical checks, use the `c1cc0df` checkout with locally acquired
  source files. The current audit runner checks the same input/features/numerical
  baselines after repairs and records changed file identities transparently;
  frozen preflight hashes and original results were not rewritten.

**Verdict:** the software path is now better guarded and tested. The limiting
issue remains source-dependent appearance features with too few independent
holds. Fix the representation/data design before claiming final-product quality.

**Not checked:** blind MB/GuiFiR evaluation, new independent human ground truth,
exact sounded notes, unsupported-chord calibration, long-video stress or a full
new training run on a large corpus. No reserved evaluation media were opened,
and no course messages/submissions were made. This was a code/evidence audit,
not a guarantee of security or performance on all inputs.

AI disclosure: Codex and subagents performed the review, generated diagnostics,
implementation/tests and report text, and ran the checks. The group must review
and disclose that assistance in its course materials.
