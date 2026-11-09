# Run the leading finger-position prototype

The frozen unaugmented `rbf3` model is the strongest current comparison candidate. Its chord head uses estimated2D/3D finger relationships. The shipped app default is preserved. Supply an image cropped around the fretting hand and nearby neck; wide-scene hand selection is unverified.

From repository root, using the prepared isolated runtime and hash-pinned local model assets:

```sh
PYTHONPATH=scratch/joint_world_direct_20261109/deps \
MPLCONFIGDIR=scratch/joint_contact_20261109/mpl_cache \
VECLIB_MAXIMUM_THREADS=2 \
scratch/joint_contact_20261109/runtime/bin/python -B \
predict_joint_chord.py path/to/hand_image.png --protected
```

Omit `--protected` to run the finger model alone. With the flag, JSON includes both raw joint-based prediction and the frozen RGB+C-correction path. Scores are uncalibrated. A single-call timer excludes startup and is not the100-call benchmark. The complete pre-scoring source/model freeze is checked; mismatches stop inference. Source provenance and asset restoration hashes are in the preceding GuiFiR and direct-world runtime manifests. This local runtime is not installed globally or packaged as a portable application.

Matched results:raw tutorial C5/G10/D10 of10 each;Will C12/13,G13/13,D14/14;HF C8/14,G10/14,D11/15. Protected C is5/10,12/13,14/14 while preserving RGB G/D9/10,11/14,7/11. These are reused development inputs. Raw and protected paths trade C against G on some photos, so report both.

Primary raw median/p95=42.85/45.00ms;protected75.46/79.43ms on10 available fields,10warmups,100calls. No live-camera/chord-change timing or new-player reliability is established. Tutorial C misses concentrate in one source group; unsupported chords and physical string/fret/contact correctness remain unverified. This is a first-position C/G/D hand-shape prototype,not a complete tablature system. No course submission or default promotion occurred.
