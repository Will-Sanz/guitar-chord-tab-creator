"""Evaluate the current Colab continuation on one fresh, fully frozen guitarist cohort."""
import argparse
from pathlib import Path

import score_five_confirmation as validation

original=validation.original
read,sha=validation.read,validation.sha256
ROOT=validation.ROOT
PREVIOUS_ONNX="43dd427117867e207be3fe4c50f8d7e9d510338e839aff1413b8293f90f86a8a"
DATA_SHA="4fd74a7eadd0824cf4a3da17ae161ad3b825d5ed31d6e7374af3916823a45478"
PRIOR=(*validation.PRIOR_TESTS,validation.EXPANDED_TEST,
       ROOT/"results/five_confirmation_shapes_2026_12_04/manifest.json",
       ROOT/"results/five_confirmation_views_2026_12_04/manifest.json")
RECIPES=("balanced-continued-head","new-camera-continued-head","recent-camera-continued-head")


def main(args):
    candidate=args.candidate
    meta,selected,protocol,parity=[read(candidate/p) for p in ("model.json","selection.json","protocol.json","onnx-validation.json")]
    inputs=read(args.training_inputs)
    identity=selected["identity"]
    if (identity!=protocol["identity"] or protocol["hardware"]!=selected["hardware"] or
        selected["hardware"]["provider"]!="Google Colab" or selected["hardware"]["device"]!="cpu" or
        selected["independent_test_used_for_selection"] or protocol["heldout_test_loaded"] or
        identity["previous_onnx_sha256"]!=PREVIOUS_ONNX or identity["data_sha256"]!=DATA_SHA or
        inputs["archive_sha256"]!=DATA_SHA or inputs["fitting_rows"]!=2109 or
        not validation.matches_source(args.training_code,identity["code_sha256"])):
        raise ValueError("The selected model is outside the registered Colab continuation.")
    records=[read(candidate/f"{name}.json") for name in RECIPES]
    if tuple(r["name"] for r in records)!=RECIPES or any(len(r["history"])!=identity["epochs"] for r in records):
        raise ValueError("Missing fit records.")
    winner=max(records,key=lambda r:validation.development_rank(r["validation"]))
    if any(winner[k]!=selected[k] for k in ("name","epoch","validation")):
        raise ValueError("Model selection did not use the registered development-only rule.")
    def decisions(score):
        return [(h["player"],h["hold"],h["truth"],h["predicted"]) for h in score["holds"]]
    if len(decisions(parity))!=49 or decisions(parity)!=decisions(winner["validation"]):
        raise ValueError("The browser export differs at development replay.")
    reference=read(args.website/"model.json")
    if reference["labels"]!=original.CONTROL_LABELS or reference["onnx_sha256"]!=original.CONTROL_SHA:
        raise ValueError("Use the published website reference.")
    for folder,info in ((candidate,meta),(args.website,reference)):
        if Path(info["file"]).name!=info["file"] or sha(folder/info["file"])!=info["onnx_sha256"]:
            raise ValueError("A browser model file differs from its receipt.")
    prior_info={**meta,"file":args.previous.name,"onnx_sha256":PREVIOUS_ONNX}
    if sha(args.previous)!=PREVIOUS_ONNX:
        raise ValueError("The 73.3% predecessor differs.")
    if meta["cutoff"]!=.4 or meta["labels"]!=original.FOCUS+["unknown"] or meta["crop"]!="fretboard":
        raise ValueError("The release vocabulary or preprocessing changed.")
    frozen,holds,groups,rows,images=original.frozen(args.data,args.freeze)
    if frozen["primary_target_holds"]!=30 or frozen["control_holds"]!=9 or frozen["players"]!=3:
        raise ValueError("Release requires the complete fresh 30-hold test and nine controls.")
    if frozen["manifest_sha256"] in {sha(p) for p in PRIOR}:
        raise ValueError("A previously exposed test was supplied.")
    validation.verify_separation(holds,args.freeze,inputs,selected,PRIOR)
    fresh=original.score(images,meta,candidate,"fretboard",True,frozen,holds,groups,rows)
    earlier=original.score(images,prior_info,args.previous.parent,"fretboard",True,frozen,holds,groups,rows)
    website=original.score(images,reference,args.website,"hand",False,frozen,holds,groups,rows)
    release=original.release(fresh,website)
    release.update(prior_correct=earlier["primary"]["correct"],prior_false_accepts=earlier["controls"]["false_accepts"],
                   release_at_user_target=fresh["primary"]["correct"]>=23,selected_recipe=winner["name"],
                   graph_sha256=meta["onnx_sha256"],training_inputs_sha256=sha(args.training_inputs),
                   freeze_sha256=sha(args.freeze),scorer_sha256=sha(__file__))
    validation.save_scores(args.freeze.parent,{"five-chord-score.json":fresh,"previous-score.json":earlier,
                                                "website-score.json":website,"release-decision.json":release})
    print(release)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for param in ("data","freeze","candidate","website","previous","training-inputs","training-code"):
        cli.add_argument("--"+param,required=True,type=Path)
    main(cli.parse_args())
