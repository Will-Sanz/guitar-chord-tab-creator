# Joint/contact data search and C improvement test

**No safe C improvement was found.** Two complementary public releases were acquired and used to train a 21-joint/five-finger-contact U-Net. Expanded training improves joint error and contact F1 against the small pilot, but contact classification still fails a trivial baseline. The raw chord models lose G/D successes. Both validation-selected C corrections are disabled; the existing RGB reference is retained and app defaults are unchanged. Identical combined scores below are baseline fallback, not a new-model gain.

## The data we found and actually used

| Release | Useful labels | Training / monitoring crops | Limits |
|---|---|---|---|
| [Contact4D](https://huggingface.co/datasets/Jyun-Ting/Contact4D), [official project](https://jyuntins.github.io/Contact4D/) | 21 model-assisted 3D joint references per hand, camera calibration and measured fingertip contact states | 4,457 / 400 | Furniture assembly. Projected poses include occluded joints; confidence is not per-camera visibility. Contact is not guitar pressure, string identity or fret identity. Publisher dataset card lists MIT. |
| [Guitar Transcription Dataset](https://www.kaggle.com/datasets/jacksonlightfoot/guitar-transcription-dataset), Lightfoot / Wijesinghe, version 1 | Per-finger press, string and fret arrays | 163 / 28 | No joint pixels or contact-point pixels. Only binary press states supervise this experiment; source string/fret values are retained for future calibrated assignment. CC BY-NC-SA 4.0. |

The Hugging Face catalog survey returned 52 guitar datasets. Primary-source audits did not verify a guitar release with both the dense joint pixels and exact contact locations needed for the complete pipeline. This is not proof none exists. MMIP and other candidates are recorded in the [source audit](../joint_contact_2026_11_09/source_audit.json); unverified camera/contact labels were not manufactured.

Contact4D uses seven first captures: training from sessions 01/03/05/07/09/11; session 02 is entirely monitoring. The original session-01 monitoring/reserve frames stay outside expanded training and selection. There are 560 training time instants with correlated camera/hand views, not 4,457 independent guitar examples. Person overlap across sessions is unresolved. Six added archives total 27.47 GB and were checked against publisher LFS SHA256/size. Newly created staging archives were removed after verified preparation; prepared inputs and the original pilot archive remain local. GuiFiR official validation/test and MB reserves were unused.

The guitar audit inspected 1,995 label rows and sampled 388 originals, one middle frame per five-frame hold. Only 191 yielded usable assisted hand crops; all 197 failures are retained in the audit. Recording-level monitoring is not person-independent. No exact canonical open-C positive-cell pattern occurs in the audited labels; other C voicings are not ruled out. A source press-state wording ambiguity, unknown thumb labels, missing contact fields and absent guitar joint targets are explicitly recorded/masked. No raw source media or annotation arrays are in Git. See [terms and attribution](DATA_AND_MODEL_TERMS.md).

## Training and matched component checks

The assignment-derived U-Net retains all 21 joint filters and adds five contact logits. The pilot trained for 12 epochs on one short Contact4D sequence plus guitar press crops. The expansion fine-tuned that checkpoint for six GPU epochs on 4,620 training crops, with 428 monitoring crops, rotation/translation/scale/brightness augmentation, masked losses and source/class weighting. Epoch 6 was selected by monitoring loss; training took about 367 seconds before final monitoring. Seeded MPS training emitted an unsupported-determinism warning, so bit-identical retraining is not claimed. More data, extra optimization and corrected weighting change together; this is not an isolated data-size ablation.

Both frozen checkpoints were compared on exactly the same 400 session-02 crops and 28 guitar monitoring crops. Joint coordinates below use integer heatmap maxima; contact threshold stays fixed at 0.5. Contact4D crops use reference-derived bounds, while guitar crops include only successful assisted detections. These are component diagnostics, not end-to-end coverage or a blind-player test.

| Component / metric | Pilot | Expanded | Always-contact baseline |
|---|---:|---:|---:|
| Contact4D mean joint error, pixels at 128px | 16.44 | 13.80 | — |
| Contact4D joints within 5px | 2,873/8,400 | 3,754/8,400 | — |
| Contact4D contact F1 | 0.096 | 0.647 | 0.819 |
| Guitar press F1, 112 known finger labels | 0.180 | 0.685 | 0.809 |
| Guitar press accuracy | 34.8% | 58.0% | 67.9% |
| Guitar press balanced accuracy | 48.3% | 53.0% | 50.0% |

**The F1 increase alone does not establish useful contact recognition.** Most monitoring labels are positive. The expanded contact head still underperforms always predicting contact in F1 and ordinary accuracy, and its guitar balanced accuracy is close to chance. There is no guitar joint ground truth to establish guitar localization accuracy or exact string/fret contacts.

![Matched component results](component_metrics.png)

## C selection and reused footage results

The chord head uses joint relationships, a fitted long-line direction and five predicted contact scores, with no RGB embeddings. Neither this line direction nor binary contact identifies six physical strings and numbered frets. A separate combined path retains the existing RGB model and only allows a confident correction to C. Existing C scores remain unchanged; missing geometry keeps the RGB reference. Pure geometry is reported separately with unknowns included.

Heads use the unchanged 1,058 original-view training inputs. Only 100 produce usable assisted features. A pre-score diagnostic found no detected hand in the only RGB C error among the six old validation C photos. The [fixed-field fallback](../joint_contact_field_2026_11_09/PROTOCOL.md) therefore tries the same network on the existing hand field when assisted geometry fails; it gets a separately fitted head and 1,058 finite feature rows. Finite fallback geometry is not verified hand presence or correct joints.

Both variants compare C weights 1/2, head epochs 10/20/30 and the declared threshold grid on the same 58 old validation photos, including 34 other chords. Every previously correct G/D validation example is protected. The fallback has one C-gaining configuration, but it loses **four** correct G/D examples. Neither variant has a safe C gain; both select threshold 1.01, disabling corrections. Their exact tie selects the assisted variant by the predeclared preference. The native validation RGB counts reproduce C 5/6, G 2/9, D 8/9.

Both code/head/checkpoint sets and the cross-variant choice were frozen at 03:48 UTC before opening new footage comparisons. The first pilot's scores had been generated earlier and deliberately left unopened during expansion/selection. No model or threshold changed after opening them. All following data are **reused development comparisons**, not new blind evidence.

| Tutorial holds, 10 per chord | C | G | D | Total |
|---|---:|---:|---:|---:|
| Existing RGB reference | 1 | 9 | 10 | 20/30 |
| Raw paired-label pilot | 0 | 3 | 2 | 5/30 |
| Raw expanded assisted model | 2 | 0 | 1 | 3/30 |
| Raw expanded fixed-field fallback | 4 | 5 | 3 | 12/30 |
| Protected combined paths, correction disabled | 1 | 9 | 10 | 20/30 |

| Other reused inputs | Existing RGB C / G / D | Raw assisted C / G / D | Raw fixed-field C / G / D | Protected combined C / G / D |
|---|---|---|---|---|
| Will, 40 frames | 0/13 · 11/13 · 14/14 | 0/13 · 0/13 · 0/14 | 7/13 · 0/13 · 0/14 | 0/13 · 11/13 · 14/14 |
| HF, 43 frames | 12/14 · 7/14 · 11/15 | 2/14 · 1/14 · 0/15 | 4/14 · 1/14 · 5/15 | 12/14 · 7/14 · 11/15 |

Assisted geometry is available on 37/60 tutorial frames, 0/40 Will frames and 7/43 HF frames. The fallback produces finite geometry on all 143 fields, but its Will predictions make 19 false C calls on G/D frames. Producing more coordinates does not prove physical localization. Unknown predictions and crop failures stay in the denominators. Both combined paths preserve G/D because correction is disabled, and both fail the required strict tutorial C gain.

## Speed, verification and remaining work

| CPU processing, four Torch threads | Median | p95 |
|---|---:|---:|
| Expanded assisted path | 90.5 ms | 100.5 ms |
| Expanded fixed-field fallback path | 70.5 ms | 82.0 ms |

Each benchmark uses 10 warmups and 100 iterations cycling through ten usable fields, with usable geometry in all measured iterations. It includes assisted detection, U-Net prediction when needed, geometric features, RGB reference and correction logic. The chosen fields and branches differ, so these are not a controlled speed comparison between crop policies. Capture, initial hand-field setup, physical board calibration, temporal smoothing and chord-change response are excluded. No live one-second response claim is established. The pilot's single-field timing is retained separately.

Verification: 110 tests in the supported app runtime passed, with 18 optional-training skips; all 58 selected training/runtime tests passed in the isolated Torch/MediaPipe runtime. Standard-library rechecks recount all class metrics, missing observations, hold averaging, correction decisions, frozen hashes, baseline reproduction and validation-only selection. Historical report rechecks pass. All 25,221 assignment files retain size/mtime, and key hashes match the original inventory. The original environments, app defaults, demo and slides remain unchanged.

Two implementation corrections are retained rather than hidden: the original pilot's unsupported peak-mass visibility cutoff and its initially mismatched 128px validation diagnostic were corrected before footage evaluation; the expanded training's batch-mean weighting error was stopped after epoch 1, before any monitoring checkpoint, and restarted from the unchanged pilot. Protocols, aborted history, input hashes and the earlier diagnostic heads remain available. The full app suite requires its supported Python runtime; a trial in the Python 3.10 training environment failed for unrelated legacy Python/audio dependencies, so it is not counted as a passing full-suite run.

The next justified model work needs guitar-specific, reviewed joint and visible finger-pad/contact labels tied to a calibrated string/fret grid, especially open C across people and views. Current public supervision has not supplied those complete labels. A jointly trained hand-presence/visibility model and a clearer observable camera condition also need verification. Further generic pretraining or forcing C predictions would not satisfy the G/D requirement. Preserve the current model until a frozen evaluation supports replacing it.

Artifacts: [source counts and hashes](source_audit.json), [component comparison](component_comparison.json), [trivial baselines](component_baselines.json), [validation selection](comparison_selection.json), [reused results](reused_results.json), [fallback results](../joint_contact_field_2026_11_09/reused_results.json), [reproduction](REPRODUCE.md).
