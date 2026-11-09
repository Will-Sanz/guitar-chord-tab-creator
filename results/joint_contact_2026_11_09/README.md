# Initial paired joint/contact pilot

This retained 12-epoch feasibility run uses 480 correlated hand/view training crops from one short Contact4D sequence plus 163 guitar press crops. It trains an assignment-derived 21-joint U-Net and five binary contact logits. Actual source references, masks, licenses and exclusions are in [source_audit.json](source_audit.json); no guitar joint pixels or exact contact-point labels are invented.

The matched native-input validation finds no safe C improvement, so correction is disabled at threshold 1.01. Pure geometry gets tutorial C/G/D 0/3/2 out of ten each; the combined path reproduces the RGB baseline 1/9/10. Will raw geometry gets no correct frames. Baseline fallback is not a new-model gain.

The initial temporal component monitor has 14.84px joint error at 128px and contact TP/FP/FN 16/9/372. Its tiny, correlated split does not establish cross-person performance. A later expansion selects its checkpoint and heads before these footage scores are opened, then compares both checkpoints on the same held-capture/guitar crops. See the [full expanded results and failed C/G/D gates](../joint_contact_expanded_2026_11_09/README.md), [reproduction](REPRODUCE.md) and [shared source/checkpoint terms](../joint_contact_expanded_2026_11_09/DATA_AND_MODEL_TERMS.md).

Retained diagnostics record the unsupported peak-mass cutoff correction and the initial 128px validation mismatch; only the corrected native-input selection drives the reused evaluation. All old models and app defaults remain unchanged.
