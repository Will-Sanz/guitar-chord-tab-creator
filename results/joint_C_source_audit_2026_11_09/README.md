# Source-label follow-up

The cached source record marks per-hold labels as sequence-plus-visible-shape judgments,with no on-screen per-hold chord labels and no human contact verification. Its video-only local copy has no audio stream,so sounded pitch cannot be checked from that file. The cached primary transcript names a G/C/D drill; that does not establish exact voicing or contact at every sampled time. A later,out-of-comparison section discusses moving a C shape up the neck for D,illustrating why intrinsic finger shape alone cannot determine absolute chord pitch without fretboard position. No Cadd9 or other alternative label is confirmed here. Original labels,denominators and every old score are preserved. The source was already provisional; this follow-up strengthens the need for independent voicing/geometry checks rather than silently relabeling model errors.

[Primary lesson](https://www.youtube.com/watch?v=0WDpX60wC9Y). Cached source video/transcript hashes remain local; no raw media or transcript is redistributed.

# Tutorial C failure audit — source concentration

The hybrid model gets all five C holds from anonymous tutorial source group1 and misses all five from group2. These are10 two-frame held-shape samples, correlated within two original recordings. The five misses should not be interpreted as five unrelated users or independent camera setups. No labels,held-out splits or model weights were changed.

| Anonymous source group | C held shapes | Correct raw hybrid |
|---|---:|---:|
| 1 | 5 | 5 |
| 2 | 5 | 0 |

## What was inspected

Read the exact143-frame development comparison and frozen hybrid rbf3 hold predictions. For the first frame of each C hold, inspect the original224px RGB field,RTMPose projected skeleton,and independently regressed MediaPipe image joints projected back from the supplied crop. The local672x2500 montage and detailed estimates are preserved under ignored scratch and pinned by SHA256. Raw tutorial imagery/source identities are not redistributed. This was static file inspection; no GUI,camera or source notebook was run.

The two source groups show noticeably different projected grips and visibility: thumb placement and the apparent unused-finger arrangement vary; overlapping fingertips make some joint identities difficult to assess visually. Both generic pretrained estimators broadly follow the hand silhouette, but that agreement does not validate hidden fingertips or contact points. Without joint/contact ground truth,the montage cannot establish which model is anatomically correct or whether joint estimation versus chord-head generalization causes each error. No annotation was invented from these pictures.

## Interpretation and next controlled test

C50% tutorial recall reflects a source/camera/pose gap concentrated in one group. The positive result on Will12/13 C does not remove this weakness. Whole-hand pairwise distances include thumb and unused-finger relationships,which may encode grip style rather than fretting shape. Test a fixed working-finger subset with the same training cache and frozen comparison rules; retain the little finger in the primary because G may depend on it. The separate three-finger control must show any G regressions. This hypothesis is not a demonstrated cause.

The audit is a development diagnostic,not a blind evaluation or new classifier result. No trained checkpoint,inference-speed claim,physical-contact mapping or promotion follows from it. All previous full confusion matrices and failed variants remain. [Aggregate audit and artifact hashes](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/main/results/joint_C_source_audit_2026_11_09/audit.json).
