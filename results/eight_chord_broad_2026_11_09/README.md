# Model change 5 — broader photographs and full-network training

**Rejected as a complete eight-chord recognizer.** More data and full-network fine-tuning improve most classes in the released video development split, but do not solve transfer to another instructor or Will's clips.

The pinned photo acquisition admits463 named original training groups, after blocking supplied validation/test names and previously identified overlays. Hand-centered crops replace earlier HF training views; missing hands are logged as training exclusions. These are not463 independent people. The resulting training pool contains2,497 native fields; twelve epochs train all MobileNetV2 blocks, with the declared final epoch frozen before evaluation. See [protocol](../basic_chords_2026_11_09/PROTOCOL_BROAD.md), `data_audit.json`, `artifacts.json` and `losses.json`.

| Evaluation | Correct | What the total conceals |
|---|---:|---|
| Released third performer,80 holds |75/80|G22/22, C18/19, D6/6, A2/2, E0/1, Am10/10, Dm0/3, other17/17. **No Em in this source.**|
| New Swift instructor,16 teaching windows |7/16|G0/2, C2/2, D2/2, A1/2, E1/2, Em0/2, Am1/2, Dm0/2.|
| Original tutorial comparison |21/30|Preserves all original examples, including the user-excluded source.|
| User-requested whole-source exclusion |14/15|Post-score scope decision, not a training gain or unbiased new test.|
| Repeatedly inspected Will frames |14/40|Only D is recognized.|

Both the preceding model4 control and final model5 were frozen before the Swift comparison. All32 intended frames and16 window decisions are retained with raw probabilities and grouping. Two windows per class from one source do not establish broad unseen-player performance. `NEW_INSTRUCTOR_PROTOCOL.md` records the pre-score selection; `comparison_freeze.json` links both checkpoints and the inputs. The new-source pilot target (12/16 and at least1/2 each class) fails, as does the existing seven-class recall/F1 gate. Five full supplied clips remain separate known-input checks in `results.json`; model5 scores G0/10, C0/11, D0/13, Em2/12, Am6/11 sampled frames. These crops differ from the historical40-frame audit and cannot be pooled with it.

`predictions.json` and `results.json` preserve every class/confusion matrix and probability, including failures. Run `python -B results/eight_chord_neural_2026_11_09/recheck.py` to independently recount scores, group averages, checkpoint hashes and the pilot decision without PyTorch or raw footage. Source identities, physical contacts and third-party photo overlap are not human-verified. MB and official GuiFiR reserves remain unopened. Raw training media stay local; source attributions and hashes are retained.
