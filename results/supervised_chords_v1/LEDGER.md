# Supervised chord experiment ledger

All development below is provisional AI-assisted work. Human labels/voicing review
remains outstanding. No reserved MB or GuiFiR evaluation material is used.

| Stage | Frozen evidence / result | Status |
|---|---|---|
| Initial plan | PLAN.md, reviewer approval; b427583 | Committed/pushed before training |
| Source acquisition/review | protocol.json, DATA_AMENDMENT.md, review/*.json | 51 train holds / 4 instructors ; 30 external / 2 instructors; two frames/hold |
| Exact initial input freeze | manifest.json, extraction.json, data_freeze_approval.json;81cdb79 | Independent reconstruction of 202 raw frames /404 prepared images passed; later visibility defects disclosed |
| Implementation | supervised_{prepare,model,train}.py; optional .pt inference | 60 ordinary tests (three Torch-only skips), eight separate Torch tests; gate self-check; CI passing |
| Initial ladder | initial_fit/; seed581; whole-instructor selection | Completed; hand 10+5, context 30+15 epochs; 23.43 elapsed minutes on CPU |
| Initial external decision | initial_external/ and initial_verdict.json | Failed: 17/30, F1 .452,C 0/10; frozen 19/30, .556; external set now exposed |
| Initial result/runtime review | review/initial_*; retained_v5_demo/ | Independent results and both runtime paths verified; committed/pushed 6e8d512 |
| Single framing correction | CORRECTION_PLAN.md; CROP_CHANGES.md; protocol_crop.json | Seven hand setups + six context frames repaired; same 81 holds; unscored preflight drafts preserved |
| Corrected input freeze | manifest_crop.json; extraction_crop.json; correction_data_freeze_approval.json | All 202 identities fixed, 148 hand / 6 context inputs changed; committed/pushed 36e7060 BEFORE fit |
| Corrected ladder / decision | crop_fit/; same seed/folds/grids | Completed in 20.06 elapsed minutes on CPU; hand 20+10/context 30+15; 17/30, F1 .450,C 0/10; numerical gates fail; no promotion |
| Final documentation, native TA deck, assignment guard | README.md, REPRODUCE.md, TA_CHECKIN.md | Complete: corrected metrics/runtime independently verified; assignment unchanged; seven-slide native deck updated/exported/reviewed; all experiment changes pushed in `91abeb4`, both CI jobs passed. Final deck evidence is included with this ledger. |

Assignment baseline: 25,221-file inventory and six critical SHA256 hashes were
recorded before any experiment. The existing assignment Python environment is
used with bytecode disabled; no assignment code, notebook cells or checkpoints
are executed/imported for this classifier. The full inventory is local/ignored,
with its hash and critical hashes tracked. The final guard matches all 25,221 paths, file sizes and modification times plus
the six critical content hashes (assignment_after.json).

The numerical performance target remains unmet after both scored ladders. A
completed bounded experiment, reproducible code and honest negative evidence do
not by themselves mean the classifier is ready for general use or earns a grade.

Final native deck snapshot: [ta_deck.pdf](ta_deck.pdf); native revision and visual/readback hashes in native_slides_update.json. Interactive Slides playback was not tested because this task used background tools only. CI for the completed experiment is recorded in checks/ci_91abeb4.json.
