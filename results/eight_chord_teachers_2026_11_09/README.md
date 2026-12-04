# Model changes 6 and 7 — explicit eight-chord teaching supervision

**Both fail the original Good Guitarist pilot.** Model 7 substantially improves the supplied Em/Am clips, but regresses on C/G/D. Neither replaces the frozen three-chord baseline. A later frozen comparison recognizes all eight classes in short Marty teaching moments; model 7 is retained for the experimental eight-class demo profile. See the [complete matched results and correlation limits](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/3a5bea50b4ae806ae2409df993981cf4aafadc06/results/eight_chord_centered_2026_11_09/README.md).

Add96 teaching fields from Swiftlessons/Rob Swift (32previously exposed fields, now training), GuitarMasteryMethod/Owen (32fields: seven target chords and F-as-other) and JustinGuitar (32fields: all eight). Source URLs, exact intervals, crops, hashes and class counts are in the [data audit](data_audit.json). The resulting pool has2,593 native training fields. Initial untrained preparations included camera cuts, hand releases and a misplaced C crop; their audits and pre-inference corrections are preserved. Final exact model-input galleries were reviewed before training. Teaching speech/diagrams provide provisional chord labels; diagrams are excluded from model inputs. No physical contacts or identities in third-party photos are human-verified.

6fits the existing441-dimensional2D+3D relationship kernel on2,424 available fields, with every unavailable training field logged. 7fine-tunes all image-network blocks for8epochs from5. Both use the predeclared final state, fixed .4cutoff and source/class/capture balancing. Their hashes were frozen before the new Good Guitarist comparison; this is one known new instructor source, with unresolved possible third-party-photo identity overlap. See [pre-fit protocol](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/3a5bea50b4ae806ae2409df993981cf4aafadc06/results/basic_chords_2026_11_09/PROTOCOL_TEACHERS.md).

| Matched scope |6: joints|7: image|
|---|---:|---:|
| Good Guitarist,16teaching windows|7/16|9/16|
| Released third performer,80holds|71/80|61/80|
| Original tutorial comparison|23/30|24/30|
| User-requested source exclusion|15/15|15/15|
| Repeated Will frame audit|1/40|2/40|
| Repeated HF photo audit|18/43|22/43|

Good Guitarist windows per class (6/7): G2/2and2/2, C0/2and0/2, D2/2and2/2, A2/2and2/2, E1/2and2/2, Em0/2and0/2, Am0/2and0/2, Dm0/2and1/2. The target12/16with at least1/2EVERY class fails. Several window pairs belong to the same held shape; they are not16 independent performances. Model5's7/16Swift score is a DIFFERENT instructor benchmark and cannot be presented as a matched gain here.

The separate full supplied-clip check scores, inG/C/D/Em/Am order, are6:0/10,0/11,6/13,0/12,1/11;7:1/10,0/11,0/13,10/12,9/11. These are repeatedly exposed within-recording development clips, not unseen-player tests. They also use a different crop/sample schedule from the historical40-frame audit. Do not pool the scores. Other-class false positives and unknown calls remain in the ledgers.

CPU preprocessing and inference at p95 took 49.2 ms for model 6 and 48.1 ms for model 7, excluding video decoding and the interface. That supported playback integration, where recognition accuracy remained the limiting factor. The archived prediction ledger retains every probability and grouping. The archived results retain all confusion matrices and class supports. Changes 6 and 7 are the fitted iterations. [Prediction ledger](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/3a5bea50b4ae806ae2409df993981cf4aafadc06/results/eight_chord_teachers_2026_11_09/predictions.json) · [Results](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/3a5bea50b4ae806ae2409df993981cf4aafadc06/results/eight_chord_teachers_2026_11_09/results.json)

The independent recount verifies checkpoint hashes, decisions, probability averages and counts using Python’s standard library. Run it from the archived revision.

```sh
git worktree add --detach ../fret-experiment-history 3a5bea50b4ae806ae2409df993981cf4aafadc06
cd ../fret-experiment-history
python3 -B results/eight_chord_neural_2026_11_09/recheck.py
```
