"""Score the selected later-layer fit on a new, independently frozen cohort."""
import argparse
from pathlib import Path

import score_five_more as previous

check=previous.validation
original=previous.original
read,sha=previous.read,previous.sha
ROOT=previous.ROOT
ARCHIVE_SHA="8ab6c90aa18bf45326b8d2a7920589bd8c8ac5b4aaed6066aafaf0e75f1fe44c"
ARMS=("wide-finetune","paired-finetune")
PRIORS=(*previous.PRIOR,ROOT/"results/five_confirmation_next_2026_12_04/manifest.json")


def main(args):
    source=args.candidate
    model,chosen,protocol,parity=[read(source/f"{name}.json") for name in ("model","selection","protocol","onnx-validation")]
    identity=chosen["identity"]
    fitting=read(args.training_inputs)
    if (identity!=protocol["identity"] or protocol["hardware"]!=chosen["hardware"] or
        chosen["hardware"]["provider"]!="Google Colab" or chosen["hardware"]["device"]!="cpu" or
        protocol["heldout_test_loaded"] or chosen["independent_test_used_for_selection"] or
        identity["data_sha256"]!=ARCHIVE_SHA or fitting["archive_sha256"]!=ARCHIVE_SHA or
        identity["initial_onnx_sha256"]!=previous.PREVIOUS_ONNX or fitting["fitting_rows"]!=2304 or
        model["checkpoint_sha256"]!=chosen["checkpoint_sha256"] or
        not check.matches_source(args.training_code,identity["code_sha256"])):
        raise ValueError("The selected later-layer fit is not the registered Colab experiment.")
    arms=[read(source/name/"result.json") for name in ARMS]
    if tuple(r["name"] for r in arms)!=ARMS or tuple(protocol["arms"])!=ARMS or any(r["identity"]!=identity for r in arms):
        raise ValueError("Both registered fits are required.")
    winner=max(arms,key=lambda r:check.development_rank(r["validation"]))
    if any(winner[k]!=chosen[k] for k in ("name","epoch","validation","checkpoint_sha256")):
        raise ValueError("The candidate must be the development winner.")
    def signature(payload):
        return [(r["player"],r["hold"],r["truth"],r["predicted"]) for r in payload["holds"]]
    if len(signature(parity))!=49 or signature(parity)!=signature(winner["validation"]) or model["labels"]!=original.FOCUS+["unknown"] or model["crop"]!="fretboard" or model["cutoff"]!=.4:
        raise ValueError("The exported model or its development replay differs.")
    benchmark=read(args.website/"model.json")
    for folder,meta in ((source,model),(args.website,benchmark)):
        if Path(meta["file"]).name!=meta["file"] or sha(folder/meta["file"])!=meta["onnx_sha256"]:
            raise ValueError("The registered graph hash differs.")
    if benchmark["onnx_sha256"]!=original.CONTROL_SHA or benchmark["labels"]!=original.CONTROL_LABELS or sha(args.previous)!=previous.PREVIOUS_ONNX:
        raise ValueError("A comparison graph differs.")
    frozen,holds,groups,rows,images=original.frozen(args.data,args.freeze)
    if ((frozen["primary_target_holds"],frozen["control_holds"],frozen["players"])!=(30,9,3) or
        frozen["manifest_sha256"] in {sha(m) for m in PRIORS}):
        raise ValueError("Use a full fresh 30-hold cohort with nine unsupported controls.")
    check.verify_separation(holds,args.freeze,fitting,chosen,PRIORS)
    current=original.score(images,model,source,"fretboard",True,frozen,holds,groups,rows)
    control=original.score(images,benchmark,args.website,"hand",False,frozen,holds,groups,rows)
    prior=original.score(images,dict(**{k:v for k,v in model.items() if k not in ("file","onnx_sha256")},
                           file=args.previous.name,onnx_sha256=previous.PREVIOUS_ONNX),
                           args.previous.parent,"fretboard",True,frozen,holds,groups,rows)
    decision=original.release(current,control)
    decision.update(prior_correct=prior["primary"]["correct"],prior_false_accepts=prior["controls"]["false_accepts"],
                    release_at_user_target=current["primary"]["correct"]>=23,
                    selected_recipe=chosen["selected"],training_input_sha256=sha(args.training_inputs),
                    freeze_sha256=sha(args.freeze),selection_sha256=sha(source/"selection.json"),scorer_sha256=sha(__file__))
    check.save_scores(args.freeze.parent,{"release-decision.json":decision,"five-chord-score.json":current,
                                         "previous-score.json":prior,"website-score.json":control})
    print(decision)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ("data","freeze","candidate","website","previous","training-inputs","training-code"):
        parser.add_argument("--"+option,required=True,type=Path)
    main(parser.parse_args())
