# Group-recorded chord samples

Will supplied five phone recordings labeled G, C, D, Em, and Am on October 11, 2026.
Each recording contains three strums. The 15 MP4 clips under `clips/` preserve the
video and audio around those strums. Original recordings are untouched and remain
outside the repository. Source hashes, exact intervals, labels, and output hashes
are in `clips/manifest.json`; reviewed cut points are in `segments.csv`.

These are **15 segments from five original recordings**, not 15 independent takes.
All three segments of a chord share a source group, player, scene, and hand pose.
The labels come from the user's filenames; audio estimates are only corroboration.
The recordings are user-provided project material, not offered under an open license.

## Development-only protocol

`recorded_experiment.py` uses first strums for training, second strums for selecting
edge weight, and third strums for a **within-recording development holdout**. It
samples at 5 fps, excluding 0.2 seconds at the start and 0.15 seconds at the end.
This provides 51 training, 54 validation, and 48 test frames. It uses the same fixed
crop for every chord. The trained model contains only first-strum examples.

**The split is intentionally NOT source-disjoint.** It cannot establish accuracy on
new recordings. Do not describe these segments as independent train/test takes, and
do not pass them to `prepare_clips.py` as if that tool's byte-hash check could detect
recut recordings. The explicit source groups in this manifest are the provenance.

A background control excluding the fretting hand also scores 48/48, so the matched
recording result does not establish hand-shape recognition. Keep this control and
limitation with any reported score. The third strums have now been inspected during
development; they are not a reusable blind test set.

Re-create clips from the original directory into a new output folder:

```sh
python scripts/export_strums.py '/path/to/581 guitar recordings' --output scratch/recreated_strums
```

The exporter checks each clip's duration, audio/video streams, and full decoding.
It preserves original file hashes and refuses to overwrite existing output folders.
