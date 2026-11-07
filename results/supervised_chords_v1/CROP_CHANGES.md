# Exact framing changes before corrective fitting

One ROI per setup across all admitted chords. The final correction is one framing/visibility intervention; the Dave context repair means this is not a pure hand-scale causal comparison. All holds/labels/times/source bytes are unchanged.

| Setup | Initial hand ROI | Corrected hand ROI | Context |
|---|---|---|---|
|tom_godfrey_fixed|[0.27, 0.4, 0.59, 0.95]|[0.34, 0.43, 0.56, 0.81]|Unchanged|
|jo_bywater_fixed|[0.6, 0.22, 0.99, 0.83]|[0.71, 0.32, 0.965, 0.7]|Unchanged|
|megan_lesle_fixed|[0.52, 0.47, 0.91, 0.99]|[0.62, 0.49, 0.84, 0.92]|Unchanged|
|hal_closeup|[0.57, 0.18, 0.96, 0.89]|[0.59, 0.25, 0.9, 0.87]|Unchanged|
|tony_wide|[0.615, 0.49, 0.695, 0.695]|[0.615, 0.49, 0.695, 0.695]|Unchanged|
|tony_medium|[0.58, 0.2, 0.86, 0.59]|[0.66, 0.23, 0.84, 0.56]|Unchanged|
|dave_closeup|[0.08, 0.2, 0.65, 0.95]|[0.18, 0.14, 0.65, 0.95]|[0.31, 0.02, 0.58, 0.17] → [0.31, 0.02, 0.58, 0.12]|
|dave_practice|[0.55, 0.5, 0.96, 0.98]|[0.66, 0.44, 0.9, 0.86]|Unchanged|

Coordinates are normalized left, top, right, bottom. This changes 148/162 primary hand inputs and six Dave close-up context inputs. Tony wide (14 frames) remains unchanged because resolution/nearby graphics constrain safe framing; all 40 secondary inputs are unchanged. Dave source graphics still obscure some contacts. The corrected exact pixel boxes and input hashes are in `manifest_crop.json`.

Preflight versions v1–v5 are unscored crop drafts within this single correction. v3 failed the disjoint-rectangle guard; v4 retained an original crop, then review identified original context thumb contamination; final v5 repairs both Dave close-up rectangles. No code guard was relaxed. See the preserved superseded approvals and final approval under `review/`.
