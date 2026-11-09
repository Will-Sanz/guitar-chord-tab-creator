# GuiFiR uniform-reference control

Completed public pretrained-joint + weak string/fret training control. See the [complete comparison and interpretation](../guifir_grid_geometry_2026_11_09/README.md) for both experiments, all C/G/D results, ablations, timing and limitations.

This control selects epoch10:48.3% known-string fret accuracy versus47.4% for the training-derived constant baseline. The C correction improves photo validation but does not improve tutorial C, and fails the predeclared promotion criterion. The app default stays unchanged.

The [protocol](PROTOCOL.md), source/asset hashes, execution receipt, derived weights, aggregate monitoring metrics, validation selection, frozen runtime hashes and all reused chord predictions are retained here. Raw GuiFiR annotations, metadata, media and monitoring target ledgers remain local. Run `python -B results/guifir_geometry_2026_11_09/recheck.py` from the repository root to independently recount committed results.
