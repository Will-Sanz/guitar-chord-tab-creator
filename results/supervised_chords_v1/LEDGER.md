# Supervised chord experiment ledger

All development below is provisional AI-assisted work; human labels/voicing review
remains outstanding. No reserved MB or GuiFiR evaluation material is used.

| Stage | Frozen evidence / result | Status |
|---|---|---|
| Initial plan | PLAN.md, reviewer approval; b427583 | Committed/pushed before training |
| Source acquisition/review | protocol.json, DATA_AMENDMENT.md, review/*.json | 51train holds /4instructors;30external /2instructors; two frames/hold |
| Exact input freeze | manifest.json, extraction.json, data_freeze_approval.json;81cdb79 | Independent202raw/404prepared input reconstruction passed |
| Implementation | supervised_{prepare,model,train}.py; optional .pt inference |60core tests (3Torch-only skipped),8Torch checks passed before real fitting |
| Initial ladder | initial_fit/; seed581; leave-one-instructor-out selection | Completed; hand10+5, context30+15 epochs;23.43CPU minutes |
| External decision | initial_external/ and initial_verdict.json | Gate failed:17/30,F1.452,C0/10; frozen19/30,.556; now exposed development |
| Bounded correction | Justified from initial error analysis; freeze before fit | Pending if initial gate fails |
| Runtime, independent result audit, TA deck | Full exports and final report | Pending |

Assignment baseline:25221file inventory,6critical SHA256 hashes recorded before
any experiment. Installed assignment Python is used with bytecode disabled; no
assignment code, notebook cells or checkpoints are used in this classifier.
The full inventory is local/ignored, with its hash and critical hashes tracked.
