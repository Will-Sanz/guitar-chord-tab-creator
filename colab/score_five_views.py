"""Score the paired tight/wide study, recomputing its fixed split and training schedule without fitting."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import five_chord_views as views
import score_five_confirmation as previous

original = previous.original
ROOT = previous.ROOT
PREVIOUS_SCORER = "cf044b023cf513ccc0c1e4a8b60862f0ddc488c731819ae58d7da9428021acca"
MATCHED_TEST = ROOT/"results/five_confirmation_shapes_2026_12_04/manifest.json"


def split_receipt(archive_path, inputs):
    if previous.sha256(archive_path) != views.DATA_SHA or inputs["archive_sha256"] != views.DATA_SHA:
        raise ValueError("The fitting archive does not match the fixed paired-view study.")
    with zipfile.ZipFile(archive_path) as z:
        rows = json.loads(z.read("rows.json"))
        archived = json.loads(z.read("preparation.json"))
    if any(archived[k] != inputs[k] for k in ("training_players","development_players","training_sources","development_sources")):
        raise ValueError("The supplied source roster differs from the fitting archive.")
    for row in rows:
        if row["chord"] == "other":
            row["chord"] = "unknown"
    fit_rows=[r for r in rows if r["split"]=="train" and r.get("fretboard_file")]
    dev_rows=[r for r in rows if r["split"]=="validation"]
    fit_rows,dev_rows,effective=views.repartition(fit_rows,dev_rows,archived)
    steps=max(36,min(60,math.ceil(len(fit_rows)/views.BATCH)))
    schedule=views.sample_schedule(fit_rows,steps)
    dev_truth={(r["player"],r["hold"]):r["chord"] for r in dev_rows}
    return effective,dev_truth,steps,hashlib.sha256(schedule.tobytes()).hexdigest()


def view_candidate(folder, website, training_archive, inputs_file):
    read=previous.read
    inputs=read(inputs_file)
    selected,protocol,meta,replay=[read(folder/name) for name in ("selection.json","protocol.json","model.json","onnx-validation.json")]
    identity=selected["identity"]
    if (previous.sha256(previous.__file__)!=PREVIOUS_SCORER or previous.sha256(original.__file__)!=previous.FIRST_SCORER or
            not previous.matches_source(Path(views.__file__),identity["code_sha256"]) or
            not previous.matches_source(Path(views.base.__file__),identity["parent_code_sha256"]) or
            not previous.matches_source(Path(views.expanded.__file__),identity["expansion_code_sha256"])):
        raise ValueError("A scorer or training implementation differs from the recorded version.")
    effective,dev_truth,steps,schedule=split_receipt(training_archive,inputs)
    arms,epochs,uses_expansion=previous.training_plan(Path(views.__file__))
    labels=original.FOCUS+["unknown"]
    if (protocol["identity"]!=identity or protocol["hardware"]!=selected["hardware"] or
            selected["hardware"]["provider"]!="Google Colab" or selected["hardware"]["device"]!="cuda" or
            protocol["heldout_test_loaded"] is not False or selected["independent_test_used_for_selection"] is not False or
            protocol["view_study"]!=views.STUDY or not uses_expansion or protocol["effective_split"]!=effective or
            identity["data_sha256"]!=inputs["archive_sha256"] or identity["initial_weights_sha256"]!=previous.INITIAL_WEIGHTS or
            identity["effective_split_sha256"]!=effective["membership_sha256"] or identity["sample_schedule_sha256"]!=schedule or
            identity["epochs"]!=epochs or identity["batch"]!=views.BATCH or identity["steps"]!=steps or identity["seed"]!=views.SEED or
            protocol["schedule_shape"]!=[epochs,steps,views.BATCH,2] or protocol["per_step_encoder_batch"]!=2*views.BATCH or
            protocol["js_weight"]!=views.JS_WEIGHT or protocol["arms"]!=arms or identity["labels"]!=labels or
            identity["cutoff"]!=original.CUTOFF or not selected["explicit_other_supervision"]):
        raise ValueError("The model identity differs from its registered split, schedule, hardware or arm definitions.")
    compare=selected["comparison"]
    if [r["name"] for r in compare]!=list(arms) or max(compare,key=previous.development_rank)["name"]!=selected["selected"]:
        raise ValueError("The selected arm did not win the registered development comparison.")
    for row in compare:
        name=row["name"]
        result=read(folder/name/"result.json")
        history=result["history"]
        if [h["epoch"] for h in history]!=list(range(1,epochs+1)):
            raise ValueError("An arm did not complete its registered epoch count.")
        best=max(history,key=previous.development_rank)
        validation=result["validation"]
        truths={(h["player"],h["hold"]):h["truth"] for h in validation["holds"]}
        target=[h for h in validation["holds"] if h["truth"] in original.FOCUS]
        other=[h for h in validation["holds"] if h["truth"]=="unknown"]
        if (len(target)!=row["total"] or len(other)!=row["other_total"] or
                sum(h["predicted"]==h["truth"] for h in target)!=row["correct"] or
                sum(h["predicted"]!="unknown" for h in other)!=row["other_false_accepts"]):
            raise ValueError(f"Development counts differ from individual decisions: {name}")
        if (result["name"]!=name or result["identity"]!=identity or result["crop"]!="fretboard" or
                result["normalization"]!=arms[name][0] or result["auxiliary"] is not arms[name][3] or
                result["mirrored"] is not arms[name][4] or result["paired_view_training"] is not (name=="paired-tight-wide") or
                truths!=dev_truth or len(validation["holds"])!=len(dev_truth) or result["sample_schedule_sha256"]!=schedule or
                result["epoch"]!=row["epoch"] or best["epoch"]!=row["epoch"] or
                any(validation[k]!=row[k] for k in previous.COMPARISON_FIELDS) or
                any(best[k]!=row[k] for k in previous.COMPARISON_FIELDS[2:]) or best["validation_correct"]!=row["correct"] or
                best["validation_total"]!=row["total"]):
            raise ValueError(f"Arm differs from its saved wide-only development results: {name}")
        if name==selected["selected"] and (result["checkpoint_sha256"]!=selected["checkpoint_sha256"] or
                selected["epoch"]!=row["epoch"] or validation!=selected["validation"]):
            raise ValueError("Wrong checkpoint or development decisions for the selected arm.")
    native=selected["validation"]["holds"]
    def signature(holds):
        return [(h["player"],h["hold"],h["truth"],h["predicted"]) for h in holds]
    if (signature(replay["holds"])!=signature(native) or meta["validation_hold_decisions_matched"]!=len(dev_truth) or
            meta["labels"]!=labels or meta["crop"]!="fretboard" or meta["normalization"]!="center" or
            meta["cutoff"]!=original.CUTOFF or not meta["explicit_other_supervision"] or
            meta["checkpoint_sha256"]!=selected["checkpoint_sha256"]):
        raise ValueError("Browser export differs from the selected wide-view development checkpoint.")
    baseline=read(website/"model.json")
    for root,info in ((folder,meta),(website,baseline)):
        name=info["file"]
        if Path(name).name!=name or not name.endswith(".onnx") or previous.sha256(root/name)!=info["onnx_sha256"]:
            raise ValueError("Browser graph differs from its SHA-256.")
    if baseline["labels"]!=original.CONTROL_LABELS or baseline["onnx_sha256"]!=original.CONTROL_SHA:
        raise ValueError("Website model differs from the registered nine-chord control.")
    return selected,meta,baseline,effective


def main(data,freeze,candidate,website,output,training_archive,training_inputs):
    prior_manifests=(*previous.PRIOR_TESTS,previous.EXPANDED_TEST,MATCHED_TEST)
    if (previous.read(freeze)["manifest_sha256"] in {previous.sha256(p) for p in prior_manifests} or
            output.resolve() in {p.parent.resolve() for p in prior_manifests}):
        raise ValueError("The new model requires a fourth unexposed five-chord cohort.")
    selected,meta,baseline,effective=view_candidate(candidate,website,training_archive,training_inputs)
    frozen,holds,groups,rows,images=original.frozen(data,freeze)
    effective["player_aliases"]=previous.read(ROOT/"results/five_expanded_2026_12_04/inputs.json")["player_aliases"]
    previous.verify_separation(holds,freeze,effective,selected,prior_manifests)
    a=original.score(images,meta,candidate,"fretboard",True,frozen,holds,groups,rows)
    b=original.score(images,baseline,website,"hand",False,frozen,holds,groups,rows)
    decision=previous.release(a,b)
    i=selected["identity"]
    binding=dict(scorer_sha256=previous.sha256(__file__),previous_scorer_sha256=PREVIOUS_SCORER,
                 scoring_engine_sha256=previous.FIRST_SCORER,test_freeze_sha256=previous.sha256(freeze),
                 selection_receipt_sha256=previous.sha256(candidate/"selection.json"),training_archive_sha256=i["data_sha256"],
                 training_inputs_receipt_sha256=previous.sha256(training_inputs),training_code_sha256=i["code_sha256"],
                 parent_training_code_sha256=i["parent_code_sha256"],expansion_code_sha256=i["expansion_code_sha256"],
                 effective_split_sha256=i["effective_split_sha256"],sample_schedule_sha256=i["sample_schedule_sha256"],
                 previous_confirmation_manifest_sha256=previous.sha256(MATCHED_TEST))
    for entry in (a,b,decision):
        entry.update(binding)
    decision.update(selected_recipe=selected["selected"],checkpoint_sha256=selected["checkpoint_sha256"])
    previous.save_scores(output,{"five-chord-score.json":a,"website-score.json":b,"release-decision.json":decision})
    print(json.dumps(decision,indent=2))
    return decision


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--freeze",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--website",type=Path,default=ROOT/"web")
    p.add_argument("--output",type=Path)
    p.add_argument("--training-archive",type=Path,default=ROOT/"scratch/shape_pairs/five-chord-matched-inputs.zip")
    p.add_argument("--training-inputs",type=Path,default=ROOT/"results/five_shapes_2026_12_04/inputs.json")
    args=p.parse_args()
    main(args.data,args.freeze,args.candidate,args.website,args.output or args.freeze.parent,args.training_archive,args.training_inputs)
