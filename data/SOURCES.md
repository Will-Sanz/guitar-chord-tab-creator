# Data, models, and attribution

## Included real guitar video and matching audio

**Bernd Voss — Copito Blues guitar** (2010), author/performer Bernd Voss.
Source: https://commons.wikimedia.org/wiki/File:Bernd_Voss_-_Copito_Blues_guitar.ogv
Original: https://upload.wikimedia.org/wikipedia/commons/a/a0/Bernd_Voss_-_Copito_Blues_guitar.ogv
License: **Creative Commons Attribution 2.0**, https://creativecommons.org/licenses/by/2.0/

Changes: extracted source interval 20–40 seconds; re-encoded the picture as H.264
in `videos/bernd_voss_blues_excerpt.mp4`; removed its audio track and provided the
matching mono 22,050 Hz PCM audio separately at `audio/bernd_voss_blues_excerpt.wav`.
The annotated derivative in `results/real_video_demo` adds a crop box, experimental
predictions, and a Canny thumbnail. Any screenshots in the proposal derive from the
same attributed work. No endorsement by the creator is implied.

This is a difficult, low-resolution blues performance. It has **no verified chord
labels**, is not restricted to our five supported chords, and is included as an
integration/runtime test, not as a successful accuracy demonstration.

## Downloaded photographs (not redistributed here)

Collection: **dduka/guitar-chords**, https://huggingface.co/datasets/dduka/guitar-chords
Pinned revision: `4781653699f22293e7ee6109871565595737b1a5`.
The collection card identifies these upstream datasets:

- school, ChordDetection2.2, CC BY 4.0:
  https://universe.roboflow.com/school-sps5k/chorddetection2.2
- school, ChordDetection, CC BY 4.0:
  https://universe.roboflow.com/school-sps5k/chorddetection
- guztiart, Chord Gitar Detection, listed as Public Domain:
  https://universe.roboflow.com/guztiart/chord-gitar-detection

CC BY 4.0: https://creativecommons.org/licenses/by/4.0/
The aggregate card does not declare a single license or item-level provenance.
It also includes timestamp-named images beyond the clearly named Roboflow files.
We use it as an educational pilot under its stated training/evaluation purpose,
provide a downloader and per-file SHA-256 manifest, and do not redistribute its raw
images. Inspect upstream terms before any wider redistribution.

Selection: for each of G/C/D/Em/Am and each supplied split, sort file paths by SHA-256
of the path, then take up to 60 train / 20 valid / 20 test images. Actual counts:
300 train, 100 valid, 63 test. No player/take metadata is available; provided labels
are inherited, not manually audited. Exact pixels and named augmentation sources
are checked for overlap. No claim of player-independent evaluation is made.

The compact models in `models/` contain derived visual feature vectors and source
chord labels, not original image pixels. They are educational experimental models.

## External hand model and software

MediaPipe Hands: Zhang et al. (2020), https://arxiv.org/abs/2006.10214
MediaPipe documentation: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
Google model version 1:
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
SHA-256: `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`.
Downloaded separately, not redistributed in the repository.

OpenCV Canny: https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html
Librosa pYIN: https://librosa.org/doc/main/generated/librosa.pyin.html
Librosa chroma: https://librosa.org/doc/main/generated/librosa.feature.chroma_stft.html

No code was copied from the other student project repositories inspected during
source research. Initial project code was generated with OpenAI Codex.

## Included tuning references

- `audio/standard_stimmung.ogg`: **Standard-Stimmung**, by Wikimedia Commons user
  **Evil berry**, own work, marked **Public Domain** by the source page:
  https://commons.wikimedia.org/wiki/File:Standard-Stimmung.ogg
  Included unchanged. Six isolated-note windows at 0.3–1.3, 2.3–3.3, 4.3–5.3,
  6.3–7.3, 8.3–9.3, and 10.3–11.3 seconds are used to check E2/A2/D3/G3/B3/E4.
  The file is a published tuning reference, not a calibrated measurement standard;
  its production method was not independently verified.
- `audio/guitar_standard_tuning.ogg`: **Guitar Standard Tuning**, by **Raoul NK**,
  own work, **CC BY-SA 3.0**, https://creativecommons.org/licenses/by-sa/3.0/
  Source: https://commons.wikimedia.org/wiki/File:Guitar_Standard_Tuning.ogg
  Included unchanged under that license. Sustaining/overlapping strings make most
  tested windows unsuitable for the conservative isolated-string tuner. Results in
  `results/reference_tuning.json` retain this negative test rather than hiding it.

## User-provided project recordings

Will Sanz supplied G.MOV, C.MOV, D.MOV, Em.MOV, and Am.MOV on October 11, 2026.
We extracted three strum segments per original into `recorded_strums/clips/`,
re-encoded to H.264/AAC with correct displayed orientation, and retained source
hashes and time intervals. Filenames supply the chord labels. The originals were
not modified. These project recordings are not licensed for public reuse.
See `recorded_strums/README.md` for the source-sharing limitation and evaluation
protocol. The demo is an edited montage, not a continuous chord progression.
