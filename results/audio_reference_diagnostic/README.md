# Separate audio reference, not visual accuracy

The unchanged `audio_check.chord_evidence` is correct on 20/40 development frame
timestamps (50.0%, macro F1 0.621). The other20 receive `unknown`; there are no
wrong supported chord labels. Recall is G8/13, C2/13, D10/14; recording-majority
accuracy is2/3. This uses existing full one-second windows; timestamps in a final
partial second have no estimate and count as errors. Several frame timestamps
share one audio window, so they are not independent trials.

The method is untrained36-template chroma matching. Its richer output vocabulary
is mapped to `unknown` for unsupported labels, without selecting a forced G/C/D
answer. Its settings and rejection thresholds were not changed. All nine Will
development clips and source hashes match V5. This is offline evidence with up to
one second of lookahead, not transition or causal streaming performance.

This supplies a possible next research direction: audio may help when fingertips
are hidden. It is **not** a visual-model improvement, ground-truth label source,
or an audio/visual fusion experiment. No audio inputs were added to `predict.py`.
Speech, music, tuning, and unsupported chords remain untested here.

The hypothesis and matching/rejection rules were saved in `procedure.json`
before scoring. Reproduce in a new folder:

```sh
.venv/bin/python results/audio_reference_diagnostic/run.py --output scratch/new_audio_reference
```

Reference: [librosa harmony and chroma tutorial](https://librosa.org/doc/1.0.0/auto_tutorials/01-intro/04-harmony.html).
