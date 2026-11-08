# Local public-data geometry pilot

Source: [UCCS–UB guitar dataset / Albert](https://github.com/LincLabUCCS/Albert), revision `5d4a447eda666c6010b0ecee5f49416d1ea910f2`. Dataset author/project: [Albert Mitjans, chord detection](https://github.com/AlbertMitjans/chord-detection). No implementation from that repository is used.

`source_files.json` pins 330 original photos and their original coordinate CSVs using both Git blob IDs and SHA-256. Raw photos and coordinates are downloaded into ignored local scratch storage. The dataset repository has no standalone license; folder 0 contains images collected from Google. Public availability does not establish redistribution permission. This project retains provenance and measurements, not a rehosted photo dataset.

`labels.json` is the factual chord-label spreadsheet parsed into worksheet cell/value rows. Folder 1's spreadsheet has fewer labels than photos; no missing chord labels are invented. `scene_groups.json` contains conservative AI visual scene groupings of folder 0, supplemented by perceptual similarity when preparing the inputs. These are not verified person identities. All Nikon photos form one training source family.

The annotations are visible finger markers, fret reference points, string reference points and Nikon hand crop boxes. Missing `-1,-1` markers are excluded. These are not 21-joint anatomy labels or verified finger-pad/string contact labels. Fret references do not carry trusted absolute fret IDs. None are supplied from class templates.

Use the existing project environment for preparation; training also requires the existing optional Torch environment. No new packages are required locally.

```sh
python -B scripts/fetch_finger_fret.py --output scratch/finger_fret_20261108/albert_data
python -B finger_fret_pose.py prepare \
  --raw scratch/finger_fret_20261108/albert_data \
  --labels data/finger_fret_20261108/labels.json \
  --scenes data/finger_fret_20261108/scene_groups.json \
  --output scratch/finger_fret_20261108/prepared
python -B finger_fret_pose.py train \
  --data scratch/finger_fret_20261108/prepared \
  --output scratch/finger_fret_random
python -B finger_fret_pose.py train \
  --data scratch/finger_fret_20261108/prepared \
  --output scratch/finger_fret_assignment \
  --assignment /path/to/read-only/assignment/final_state.pth.tar
```

Preparation is deterministic and refuses to replace an existing prepared folder. The assignment checkpoint is read with restricted weight deserialization. The assignment's notebook, training folder and environment are never modified. Only the matching encoder/decoder weights are reused; the three guitar landmark heads start fresh.
