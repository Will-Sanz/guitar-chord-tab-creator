# Eight-chord neural fits: model changes 3 and 4

Both fitted models fail the declared seven-chord development readiness gate and are not promoted as complete eight-chord recognizers. Model3 fits a nine-output frozen MobileNet head; model4 fine-tunes the final image-feature blocks on exactly the same training data/views. Both were frozen before scoring.

The expanded pool has2,449 native training fields and7,347 derived affine/brightness views. New media:21 public original videos,1.23GB,20 admitted after excluding the video7/13 decoded-content/label mismatch. Videos1–6/8–14 train; released performer3 videos15–21 supply80 held intervals. Fixed narrow hand/neck crop, four guarded samples per interval; all failures remain. No Em occurs in the release. Reviewed Em tutorial intervals and source-known Em photos train; supplied Will Em footage is a separate reused diagnostic. See data_audit.json and the pre-fit PROTOCOL_NEURAL.md in the preceding result directory.

| Held performer3, independent held-interval averages | G | C | D | A | E | Am | Dm | other rejection |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Model3 frozen head |22/22|8/19|5/6|1/2|0/1|0/10|0/3|0/17|
| Model4 fine-tuned tail |22/22|19/19|6/6|0/2|0/1|0/10|0/3|2/17|

Model4 gets15/15 old filtered tutorial holds, but only14/40 old Will C/G/D frames (D only). The full supplied clips reproduce G0/10,C0/11,D13/13,Em0/12,Am3/11 sampled decisions. Do not combine these correlated sampled frames with held intervals. Full class confusion, coverage, known-input clip timelines and the failed readiness flag are preserved in results.json/predictions.json. Rare new-class support is tiny, especially E1hold.

A post-score diagnostic on up to12 native training examples per corpus/class shows model4 learns all added classes in training (all sampled A/E/Em/Am/Dm correct), while failing transfer. This rules out a simple universally swapped output-label index and supports investigating source/view generalization. It does not establish a unique physical cause. The diagnostic is local, not another model or new independent test.

Reproduce: scripts/download_chord_videos.py; eight_chord_data.py; eight_chord_neural.py train; eight_chord_neural.py score, using the separate prepared training runtime. Preparation also needs the preceding cached TA pool and pinned photo acquisitions; no source videos enter inference. Commands preserve existing outputs. MPS training took94seconds; seeded training is not claimed bit-identical. Original source data, assignment, app defaults and reserve sets stay unchanged. The broader eight-chord goal is still unmet.

Raw media/annotation arrays stay ignored. Attribution: LincLabUCCS/Albert release at5d4a447eda666c6010b0ecee5f49416d1ea910f2; manuelkeck/Guitar_Chord_Classifier at4119743ef90f8769a950e15a9a3e6967e476ebcc; dduka/guitar-chords at4781653699f22293e7ee6109871565595737b1a5; the preceding TA tutorial sources, including Tom Godfrey. Standalone Albert/Keck dataset licenses and human voicing/contact review are unresolved; local educational experiments, no raw redistribution. Code, models, analysis and prose were generated/executed by Codex and require the group's human review and AI disclosure.
