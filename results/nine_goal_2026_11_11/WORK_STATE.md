# Active nine-chord goal — November 11, 2026

Target strictly >90% on a balanced fresh-performer test, vision only, low budget, GitHub current, then improve website. User confirmed vision only and no Roboflow. No paid training used. No independent final opened. Website unchanged; target NOT achieved.

Best candidate is canonical-crop ConvNeXt 17/27 development (63.0%), selected epoch2, stopped after5completedepochs. All27 exposed holds remain: Couch/Fitchett/Nutrition,3/chord. These are development, never fresh final. Unchanged website baseline15/27=55.6%. Anonymous legacy-photo identity overlap remains unresolved.

Completed: original ConvNeXt11/27 (8epochs), expanded16/27 (16epochs), pose9/27, DINO2/27, alignedDINO4/27, alignedConvNeXt17/27 (5epochs), nativecrop16/27, spatialhead7/27 (12epochs), contrastive16/27 (10epochs). All alternatives rejected for website; see individual ledgers. No active training jobs.

Latest training data3004fields: original inputs plus33Fphoto groups,350licensedvideo fields/35holds/5creators. YB complete9-series90fields replacesold10F-onlyseed; AndyFadds10. Chordlabels AI-reviewed creator demonstrations, not expert contact annotations. Exact training/development pixels checked disjoint; no global performer independence claim. Contrastive sampler exactly equal counts/class and different-person positives; RGB-only inference.

Next: inspect newly found Kaggle public visual datasets, license/coverage/duplicates first. NathanSmallcalder v1 filecatalog4732files: G715,A698,D668,F660,C656,B608,E596,Am131; missingEm/Dm. Public download to scratch/nine_goal_20261111/kaggle_nathan_v1.zip. No training admission yet. ZIPsha257f37df3702498117998e076db35e78b90191d8f92d013a6585655ce203aa1c; 1616filenamegroups includingB. Perceptual screening found no distance<=6matches against496existingnativephotos; cannot conclude dataset independence. See public_data_screen.json. FretboardNet public dataset has unknown license and is not admitted. Jasraj5class CC BY-SA may overlap existing data. Keep raw data/checkpoints local and GitHub evidence compact.

Pending optional user question: no-setup recognition versus explicit per-player calibration. No answer means continue no-setup. Never call calibrated/support-example performance unseen-player zero-shot. PaulBurkeK9W369plz3w metadata only remains possible unscored fresh source; do not open final until justified and protocol frozen.

24 targeted tests passed earlier; benchmark controls/input hashes/source integrity checked. New scripts contain assertions. No website tests rerun because no website change. Preserve source hashes/history; no silent relabeling of evaluation failures. Partial F versus full barre variants observed but no confirmed incorrect ground truth.

## Current continuation

Public-photo prep completed:1475candidatefields, seven target classes, one variant/filenamegroup plus exactprepared dedup. Three seeded42field sheets visually reviewed; provider labels/provenance limits recorded. Training-only admitted in public_photo_review.json; anonymous identities are not independent test performers. LocalGPU session12976 running `.web-venv/bin/python nine_goal_contrastive.py --public-photos`:4479fields,8epochs, exactly2weightedexamples/class/batch, CEonly, features0..3frozen. Parentcanonicalbest17/27; sameall27developmentholds, nofreshfinal. Publicdata outputdirectoryconvnext_public_photos. Sourcecodehash frozen in declaration. Rawdata/weights ignored.

Public-photo fit terminal:8epochs complete, best16/27 at epoch1, rejected. Next localGPU session1165 runs nine_goal_dino_finetune.py:4606fields,10epochs(2head-only thenlast4blocks+norm), balanced10-imagebatches. Newminor_Fdata140proposed/127admitted/13holds; all140originals reviewed, rejects10D160release+3guideF240transitionfields. Original160proposal had misnamedTamilF355/505Gmajorbarres; excluded, source/cache preserved. Freshfinal unopened; websiteunchanged.

Pending async approval: exact email to MichaelTenoyo (published paper address) asking FretboardNet reuse license/publicdemo weights and image-to-performer mapping. Reviewable message stored locally scratch/nine_goal_20261111/author_permission_request.json. No email sent; do not send unless user explicitly approves this request. Separate earlier calibration preference remains optional/unanswered; default no-setup recognition unchanged.

DINO terminal10epochs:best13/27, rejected; strictreload+8frameCPU/MPSparity maxerror2.95e-6 verified. Fixed3ConvNeXt ensemble16/27, rejected; retainedcanonicalargmaxwithoutcutoff18/27only. CurrentliveGPUhandle90921 `.web-venv/bin/python nine_goal_contrastive.py --minor-f`:3131fields(base3004+reviewed127),8epochs, features0..5frozen, CEonly, exact2examples/class/batch, excludesNathanphotoaddition. First3epochs14/15/14of27. Freeze/source/decision torecordafterterminal. No other live trainingjobs. Noauthorpermissionresponseyet; noexternalmessage sent.
