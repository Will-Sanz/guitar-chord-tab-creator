# Image + joint eight-chord corrective fit — rejected

This is model change 2. It adds a frozen MobileNetV2 image embedding to the 441D joint descriptor and adds 700 pinned training photographs. The native training pool has 2,226 fields. Gamma and regularization stay at 1; the fixed .4 uncalibrated-score cutoff rejects most out-of-domain observations.

Validation correct known chords: G2/9, C0/6, D2/9, A0/2, E0/2, Em0/5, Am0/4, Dm1/5; source other-chord16/16. Original tutorial9/30; filtered tutorial0/15; Will0/40. All failures remain. This is not promoted.

See the preceding `basic_chords_2026_11_09` report, `results.json`, `predictions.json`, and the pre-fit `PROTOCOL_RGB.md`. Both data and representation change, so no isolated-factor improvement is claimed. Raw source media remain ignored.
