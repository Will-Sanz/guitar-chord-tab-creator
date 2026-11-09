# Completed result — linear3

## Outcome

Completed frozen comparison. Combined C/G/D gate: True. Raw G/D preserved against RGB across all three sets: True. This is a predeclared control/ablation, not a model chosen by tuning these footage results.

| Existing data / unit | Current RGB C/G/D | Raw finger model C/G/D | Safeguarded C/G/D |
|---|---|---|---|
| Tutorial30 holds (10/class) | 1/9/10 | 5/10/10 | 2/9/10 |
| Will40 frames (13/13/14) | 0/11/14 | 5/13/14 | 1/11/14 |
| HF43 photos (14/14/15) | 12/7/11 | 6/13/11 | 13/7/11 |

## Speed and limits

Raw median/p95 35.4/37.2ms; combined 67.1/70.7ms,100 calls after10 warmups. Capture, setup and smoothing excluded. Existing footage is reused development data. No new-player, verified physical-contact or live camera claim. The default remains unchanged.

## Complete comparison and preserved failures

[All three models, CV/validation choices, failure records and timing](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_graph_2026_11_09/README.md)

The four-way primary fails; the linear safeguard is the first passing C/G/D correction in this family. The three-way nonlinear model has strong standalone Will results but still misses half the tutorial C holds and loses HF C compared with RGB. Next: a predeclared palm-relative view-normalization test, with the same source data and classifiers.

## Historical pre-fit record — retained unchanged

