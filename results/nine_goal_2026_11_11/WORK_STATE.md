# Active >90% goal

User requests openly reusable training data, >90% balanced nine-chord accuracy, then website update; continue until achieved, no self-imposed one-fit cap. Active goal created. Keep GitHub updated.

Current website is model7 + F-only route, known new-source baseline 15/27=55.6%, F0/3; candidate trained 4ep in prior turn rejected8/18 vs12/18control. Prior final Fitchett/Stuart and Couch are now exposed; cannot use as blind >90% test.

Current phase: expanded-data ConvNeXt Tiny training on local GPU, process session 89206. Initial process 90162 stopped after8 completed epochs; best11/27 development, rejected. Expanded fit maximum16epochs, 2,914fields including174F, adds260licensedfields/26holds from5newknownperformers, all9represented. See PROTOCOL.md, licensed_expanded_sources/input_freeze/input_review JSON, and convnext_teachers/declaration.json. Audio+vision preference question pending (async); remains vision-only unless user permits. No paid compute. Native Colab unnecessary for this run.

Downloaded 33 additional native F groups; excluded all published valid/test stems and admitted only one augmentation per original group. Source-provided hashes verified. New model training has 2,654 fields including 144 F, with equal expected mass per output class and source/group balancing. Exposed Couch/Fitchett/Stuart held out from training, used for development selection only. Input integrity/balanced denominators/no exact pixel overlap checks passed; scripts compile. Fresh balanced performer test remains unopened and undeclared until development justifies it. Website unchanged.

Known image dataset: dduka/guitar-chords consolidates Roboflow school-sps5k/chorddetection2.2 (CC BY4,1099images,11labels missing E) + chorddetection v11 + guztiart/chord-gitar-detection (public domain,2834images,7major classes includesF/E). HF itself no license field but provenance traces upstream. Existing downloaded HF subset only8classes: G/C/D/A/E/Em/Am/Dm (463nativegroups, many aug duplicates), F not yet audited. Need public metadata further. HTTP Roboflow direct urllib returns403; web tool reads pages; native browser may expose official download. Do not bypass auth. HF API works via escalated network. Scratch root metadata at scratch/nine_goal_20261111/hf_tree.json, root train/valid/test.

Newly researched 2024 Kristian/Tenoyo Thai paper: 13457images 10people14chords, no dataset URL/public release seen (search not completed). ilDeffo GitHub oldvisionproject data unknown; README links paper. Other discovered open data GuitarSet/IDMT/Guitar-TECHS mostly AUDIO, only usable if scope authorized. GuiFiR training alreadycached900clips/29051weakperstring labels; sparse strings do not supply fullchord groundtruth, not admission-ready.

Need preserve independent new performer final reserve, choose all9balanced supports before model scores, license-verified dataset + larger robust encoder training with validation-only selection. Do not claim random-frame/augmentation leakage >90 as success.

New leads from GitHub search: VishistB/guitar_chords_dataset_v2 (412MB repo), VishistB/guitar_chords (47MB), gerelmaab/Physically_augmented_guitar_chord_dataset (externaldownload), aidankaiser47/GuitarChordClassification, cameron-cs/chordformer. Need README/license/class/person metadata audit.
