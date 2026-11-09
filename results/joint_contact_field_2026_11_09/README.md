# Fixed-field fallback ablation

This uses the identical expanded joint/contact checkpoint with a separately trained geometry head. When assisted geometry fails, it tries the existing hand field directly. Finite coordinates are not verified hand presence, visible joints or physical contact.

Raw tutorial C/G/D is 4/5/3 out of ten each, versus the existing RGB model's 1/9/10. Raw Will C reaches 7/13 while G and D both fall to zero correct. The only C-gaining validation configuration loses four correct G/D examples; correction is therefore disabled. The protected path keeps baseline performance, not a new-model improvement. CPU processing median/p95 is 70.5/82.0ms excluding capture, setup/calibration and smoothing.

See the [complete results, sources, comparison and limitations](../joint_contact_expanded_2026_11_09/README.md), [pre-score protocol](PROTOCOL.md), [reproduction](../joint_contact_expanded_2026_11_09/REPRODUCE.md) and [source/checkpoint terms](../joint_contact_expanded_2026_11_09/DATA_AND_MODEL_TERMS.md). No app default or reserved dataset changes.
