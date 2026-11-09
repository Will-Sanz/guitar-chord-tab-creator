# Latest progress — November 9, 2026

The complete historical record is saved in tabs01–39, and the first overnight model comparisons are completed in tabs40–42. All outcomes, including failures and stopped preparations, are retained. The core report below preserves its historical baseline; this update records the newer evidence.

## First passing safeguarded correction

The linear joint-relationship control adds one correct C in each existing comparison group without losing G/D: tutorial C1/10→2/10 (G9/10,D10/10 unchanged), Will C0/13→1/13 (G11/13,D14/14 unchanged), HF C12/14→13/14 (G7/14,D11/15 unchanged). This passes the declared development guard, but the C gains are small and do not establish a reliable recognizer.

## Stronger standalone finger-position result

The three-chord nonlinear joint model uses estimated joint distances and finger bends, with no RGB chord embeddings. It gets tutorial25/30 holds (C5/G10/D10), Will35/40 frames (C9/G12/D14), and HF31/43 photos (C8/G12/D11). It preserves or improves all G/D counts against RGB, while HF C drops from12/14 to8/14. The four-way primary with other-chord negatives fails on Will; it remains a recorded negative result rather than being replaced silently by the better control.

Joint-only processing is about35ms median/37ms p95 for the three-way models; adding the safeguarded RGB reference takes about67ms median/70–71ms p95. These are local compute timings, not a live camera or chord-transition measurement.

## Continuing work

The next controlled experiment normalizes estimated joints using a palm-relative affine basis, keeping the data and classifiers fixed. It rejects numerically unstable geometry and preserves every missing observation in the denominators. Photo validation finds no safe C gain, so its corrections are disabled before footage scoring. The complete frozen comparison will be recorded in new tabs. The current app default, all old models, original assignment and reserved datasets remain unchanged.

[Detailed completed joint-position results](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/9bfb270/results/joint_graph_2026_11_09/README.md)

## Historical midterm report baseline follows

