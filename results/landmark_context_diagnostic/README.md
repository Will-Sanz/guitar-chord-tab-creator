# Landmark detector context diagnostic

The frozen V5 benchmark and default MediaPipe detector were reused without
production changes. Full-frame detection and a broad crop padded by 25 percent
per side use a fixed palm-center-in-original-ROI eligibility rule, followed by
the existing largest-hand selection and geometry preprocessing.

| Variant | Usable training | Usable validation | Classification |
| --- | ---: | ---: | --- |
| Existing broad control | 37/72 | 14/40 | Skipped: no C training detections |
| Full frame with ROI selection | 50/72 | 3/40 | 0/40 correct, macro F1 0, 0/3 original recording majorities |
| Padded broad crop with ROI selection | 60/72 | 0/40 | 0/40 correct, macro F1 0, 0/3 original recording majorities |

Raw detector, ROI-eligible, and usable feature coverage are reported separately
in `coverage.json`. All 40 validation frames remain; misses count as unknown
and errors. The full-frame variant misses 37; the padded variant misses all40.
All three detected full-frame validation predictions are wrong.

The original broad coverage reproduces the earlier diagnostic exactly.
Training thumbnails generally select the intended fretting hand. The full-frame
Will G example instead shows a tiny whole-hand landmark cluster on the thumb,
a suspected false positive. `selection_audit.json` records this AI visual review
before classifier scoring. Coverage is not verified hand-detection accuracy.
Neither new context method should replace the default.

Evidence includes the predeclared procedure and hashes, all336 detection audit
records in `raw_manifest.json`,80 scored rows in `predictions.csv`, cached
landmarks, the representative hand-selection gallery, metrics, and logs.

To reproduce safely, create a fresh directory under `results/`, copy `run.py`
and `procedure.json` there, and run the copied script without arguments.
Review its gallery, then rerun the copied script with the single argument `score`.
The script refuses to overwrite recorded extraction or scores. It uses existing
assets only and verifies protocol, sample-manifest, asset, and video hashes.
Synthetic checks verify exclusion of a large unrelated hand and correct ROI
coordinate mapping from translated detection crops.

No threshold sweep, new crops chosen by results, source changes, default model
changes, downloads, or reserved-test inspection were performed. These are
small previously inspected development results; all landmark positions have
not received independent human verification.
