"""Evaluate two development-selected chord models on their one preregistered cohort."""
import argparse
from collections import Counter
from pathlib import Path
import json
import zipfile

import five_chord_diversity as diversity
import prepare_five_diversity as pack
import score_five_views as fourth

previous = fourth.previous
original = fourth.original
read, sha = previous.read, previous.sha256
ROOT = previous.ROOT
REGISTRY = ROOT / "results/five_confirmation_views_2026_12_04"
PREREG_SHA = "b35f0bff191eb4b9ee30c3c0472c33c8d33d6dc850dfd6ddc801cc3cccc48ea7"
PACKER_SHA = "e40b1877aed990049900adbfb9fe77828a82d8ad9a54b1b0b58521125de8c46f"
TRAINER_SHA = "35b7972a98cbb76119decdfbfc33edbaea89be2dbc33f73338994fb7ec89004f"
FOURTH_SCORER_SHA = "083daaf8d4ce36717c0a4631eb55e236707995d03bc130a295eb0584ca42b233"
PRIOR_TESTS = (*previous.PRIOR_TESTS, previous.EXPANDED_TEST, fourth.MATCHED_TEST)


def registration(freeze, paired_folder, training_inputs):
    path = freeze.parent / "paired-candidate-protocol.json"
    if sha(path) != PREREG_SHA or sha(fourth.__file__) != FOURTH_SCORER_SHA:
        raise ValueError("The joint registration or paired-view evaluator differs from the preregistered study.")
    protocol = read(path)
    if (sha(freeze.parent / "design.json") != protocol["design_sha256"] or
            sha(paired_folder / "selection.json") != protocol["paired_crops_selection_sha256"] or
            read(paired_folder / "model.json")["onnx_sha256"] != protocol["paired_crops_onnx_sha256"] or
            sha(training_inputs) != protocol["diversity_fitting_inputs_sha256"] or
            protocol["control_model"] != original.CONTROL_SHA or
            protocol["training_archive_sha256"] != {"paired_crops": fourth.views.DATA_SHA,
                                                     "broader_guitarist_fit": diversity.DATA_SHA}):
        raise ValueError("The registered cohort, input receipt, comparator model or fourth checkpoint differs.")
    return protocol


def training_evidence(archive, inputs):
    if (sha(pack.__file__) != PACKER_SHA or sha(diversity.__file__) != TRAINER_SHA or
            sha(archive) != diversity.DATA_SHA or inputs["archive_sha256"] != diversity.DATA_SHA):
        raise ValueError("A diversity fitting source or its immutable archive differs.")
    with zipfile.ZipFile(archive) as z:
        prep = json.loads(z.read("preparation.json"))
        weight_sha = original.file_hash(z.read("website-backbone.pt"))
    metadata = {k: v for k, v in inputs.items() if k not in ("archive", "archive_sha256", "bytes")}
    if (prep != metadata or archive.stat().st_size != inputs["bytes"] or
            prep["parent_archive_sha256"] != fourth.views.DATA_SHA or weight_sha != previous.INITIAL_WEIGHTS or
            any(prep["cross_dataset_overlap"].values()) or set(prep["retired_cohorts"]) != set(pack.RETIRED)):
        raise ValueError("Fitting provenance or the official public input receipt differs from the archived data.")
    for name, digest in pack.RETIRED.items():
        folder = ROOT / "results" / (name + "_2026_12_04")
        retired = prep["retired_cohorts"][name]
        if (retired["archive_sha256"] != digest or read(folder / "freeze.json")["archive_sha256"] != digest or
                retired["manifest_sha256"] != sha(folder / "manifest.json") or
                retired["overlap_sha256"] != sha(folder / "overlap.json")):
            raise ValueError("A retired cohort differs from its original published provenance.")
    train, dev, images, counts = diversity.base.load_pairs(archive)
    del images
    old = diversity.check_membership(train, dev, prep)
    schedules, pools = diversity.matched_schedules(train, old)
    hashes = {arm: original.file_hash(s.tobytes()) for arm, s in schedules.items()}
    return train, dev, counts, pools, hashes


def development_calls(validation, truths):
    holds = validation["holds"]
    if len(holds) != len(truths) or {(h["player"], h["hold"]): h["truth"] for h in holds} != truths:
        raise ValueError("The development results contain the wrong holds or labels.")
    counts = Counter()
    for h in holds:
        label = h["truth"]
        if label in original.FOCUS:
            counts["total"] += 1
            counts["correct"] += h["predicted"] == label
            counts[label, "total"] += 1
            counts[label, "correct"] += h["predicted"] == label
        elif label == "unknown":
            counts["other_total"] += 1
            counts["other_false_accepts"] += h["predicted"] != "unknown"
    macro = sum(counts[label, "correct"] / counts[label, "total"] for label in original.FOCUS) / len(original.FOCUS)
    if (any(validation[k] != counts[k] for k in ("correct", "total", "other_total", "other_false_accepts")) or
            abs(validation["macro_recall"] - macro) > 1e-8 or validation["labels"] != original.FOCUS + ["unknown"]):
        raise ValueError("Development decision counts or macro recall differ from the individual predictions.")
    return [(h["player"], h["hold"], h["truth"], h["predicted"]) for h in holds]


def candidate_evidence(folder, inputs_file, archive):
    inputs = read(inputs_file)
    train, dev, counts, pools, hashes = training_evidence(archive, inputs)
    selected, protocol, meta, replay = [read(folder / name) for name in
                                         ("selection.json", "protocol.json", "model.json", "onnx-validation.json")]
    identity = selected["identity"]
    sources = ((diversity, "code_sha256"), (diversity.base, "parent_code_sha256"),
               (diversity.expanded, "expansion_code_sha256"), (diversity.views, "views_code_sha256"))
    for module, key in sources:
        if not previous.matches_source(Path(module.__file__), identity[key]):
            raise ValueError(f"The exported trainer source differs: {key}")
    labels = original.FOCUS + ["unknown"]
    if (protocol["identity"] != identity or protocol["hardware"] != selected["hardware"] or
            selected["hardware"]["provider"] != "Google Colab" or selected["hardware"]["device"] != "cuda" or
            protocol["heldout_test_loaded"] is not False or selected["independent_test_used_for_selection"] is not False or
            protocol["diversity_study"] != diversity.STUDY or protocol["arms"] != list(diversity.ARMS) or
            protocol["archive_counts"] != counts or protocol["retired_cohorts_in_treatment"] != list(pack.RETIRED) or
            protocol["development_players"] != inputs["development_players"] or
            protocol["development_sources"] != inputs["development_sources"] or
            (protocol["development_target_holds"], protocol["development_control_holds"]) != (31, 18) or
            protocol["focused_pool_holds_by_player"] != pools or protocol["focused_slot_chords"] != list(diversity.FOCUS) or
            protocol["shared_slots"] != diversity.COMMON or protocol["encoder_batch"] != 2 * diversity.views.BATCH or
            identity["data_sha256"] != diversity.DATA_SHA or identity["initial_weights_sha256"] != previous.INITIAL_WEIGHTS or
            identity["development_membership_sha256"] != diversity.DEV_SHA or identity["sample_schedule_sha256_by_arm"] != hashes or
            (identity["epochs"], identity["steps"], identity["batch"], identity["seed"]) !=
            (diversity.views.EPOCHS, diversity.STEPS, diversity.views.BATCH, diversity.views.SEED) or
            identity["labels"] != labels or identity["cutoff"] != original.CUTOFF or not selected["explicit_other_supervision"]):
        raise ValueError("The fifth model is inconsistent with its two-arm Colab study or paired sample schedule.")
    truths = {(r["player"], r["hold"]): r["chord"] for r in dev}
    comparison = selected["comparison"]
    if ([r["name"] for r in comparison] != list(diversity.ARMS) or
            max(comparison, key=previous.development_rank)["name"] != selected["selected"]):
        raise ValueError("The exported selection did not win the prespecified development comparison.")
    for row in comparison:
        arm = row["name"]
        result = read(folder / arm / "result.json")
        history = result["history"]
        validation = result["validation"]
        development_calls(validation, truths)
        if [e["epoch"] for e in history] != list(range(1, identity["epochs"] + 1)):
            raise ValueError(f"Missing reported epochs in {arm}.")
        best = max(history, key=previous.development_rank)
        if (result["name"] != arm or result["identity"] != identity or result["inner_recipe"] != "wide-only-control" or
                result["crop"] != "fretboard" or result["normalization"] != "center" or
                result["auxiliary"] is not True or result["mirrored"] is not False or result["paired_view_training"] is not False or
                result["sample_schedule_sha256"] != hashes[arm] or result["epoch"] != row["epoch"] or
                best["epoch"] != row["epoch"] or any(validation[k] != row[k] for k in previous.COMPARISON_FIELDS) or
                any(best[k] != row[k] for k in previous.COMPARISON_FIELDS[2:]) or
                best["validation_correct"] != row["correct"] or best["validation_total"] != row["total"]):
            raise ValueError(f"The saved fit, epoch selection or held-out development decisions differ for {arm}.")
        if arm == selected["selected"] and (result["checkpoint_sha256"] != selected["checkpoint_sha256"] or
                selected["epoch"] != row["epoch"] or selected["validation"] != validation):
            raise ValueError("The selected epoch or checkpoint differs from the saved winning fit.")
    model_file = Path(meta["file"])
    if (model_file.name != meta["file"] or model_file.suffix != ".onnx" or sha(folder / model_file) != meta["onnx_sha256"] or
            meta["checkpoint_sha256"] != selected["checkpoint_sha256"] or meta["labels"] != labels or
            (meta["crop"], meta["normalization"], meta["cutoff"]) != ("fretboard", "center", original.CUTOFF) or
            meta["outputs"] != ["logits", "probabilities"] or not meta["explicit_other_supervision"] or
            meta["validation_hold_decisions_matched"] != len(truths) or meta["verification_frames"] != len(dev) or
            development_calls(replay, truths) != development_calls(selected["validation"], truths)):
        raise ValueError("Browser export differs from the development-selected diversity study checkpoint.")
    return selected, meta, inputs, train + dev


def test_separation(freeze, frozen, holds, rows, train_rows, inputs, selected):
    folder = freeze.parent
    overlap = read(folder / "overlap.json")
    prior = {p.parent.name: sha(p) for p in PRIOR_TESTS}
    required_pools = {"first_five_confirmation", "second_five_confirmation", "third_five_confirmation",
                      "five_train_dev", "new_expanded_training_and_development", "ku-handbook-training", "old_60", "old_30"}
    if (sha(folder / "overlap.json") != frozen["overlap_sha256"] or frozen["prior_test_manifest_sha256"] != prior or
            overlap["archive_sha256"] != frozen["archive_sha256"] or
            not required_pools <= {k for k, count in overlap["references_by_pool"].items() if count > 0} or
            frozen["exact_matches"] or frozen["strong_affine_matches"] or overlap["strong_affine_matches"] or
            overlap["reference_named_player_intersection"] or overlap["reference_source_video_intersection"]):
        raise ValueError("The registered overlap audit does not clear every earlier cohort and fitting source.")
    previous.verify_separation(holds, freeze, inputs, selected, PRIOR_TESTS)
    fitted, novel = pack.identities(train_rows), pack.identities(rows)
    if any(fitted[k] & novel[k] for k in fitted):
        raise ValueError("This test contains a training/development player, source, encoded image or RGB crop.")


def paired_counts(a, b):
    def index(score):
        return {(h["player"], h["hold"]): h for h in score["holds"]}
    one, two = index(a), index(b)
    if set(one) != set(two) or any(a[k] != b[k] for k in ("archive_sha256", "manifest_sha256", "cutoff")):
        raise ValueError("A comparison uses different test holds or cutoffs.")
    groups = {g: {"both": 0, "first_only": 0, "second_only": 0, "neither": 0} for g in ("primary", "replication", "controls")}
    for key, left in one.items():
        right = two[key]
        if any(left[k] != right[k] for k in ("source", "truth", "repetition", "group", "frame_seconds")):
            raise ValueError("Matching cohort keys have different labels, footage or timestamps.")
        group = left["group"]
        def success(h):
            return h["focused_predicted"] == ("unknown" if group == "controls" else h["truth"])
        first, second = success(left), success(right)
        groups[group]["both" if first and second else "first_only" if first else "second_only" if second else "neither"] += 1
    return groups


def main(args):
    cohort = args.freeze.parent
    output = cohort / "diversity"
    registration(args.freeze, args.paired_candidate, args.training_inputs)
    selected, meta, inputs, train_rows = candidate_evidence(args.candidate, args.training_inputs, args.training_archive)
    fourth.view_candidate(args.paired_candidate, args.website, args.paired_training_archive, args.paired_training_inputs)
    frozen, holds, groups, rows, images = original.frozen(args.data, args.freeze)
    test_separation(args.freeze, frozen, holds, rows, train_rows, inputs, selected)
    # All selection and overlap checks finish for both graphs before any test prediction.
    fourth.main(args.data, args.freeze, args.paired_candidate, args.website, cohort,
                args.paired_training_archive, args.paired_training_inputs)
    wide = read(cohort / "five-chord-score.json")
    website = read(cohort / "website-score.json")
    result = original.score(images, meta, args.candidate, meta["crop"], True, frozen, holds, groups, rows)
    control = dict(website)
    # The three models share the original evaluator. Reuse the identical nine-chord predictions.
    decision = original.release(result, control)
    i = selected["identity"]
    binding = dict(scorer_sha256=sha(__file__), scoring_engine_sha256=previous.FIRST_SCORER,
                   previous_scorer_sha256=fourth.PREVIOUS_SCORER, paired_view_scorer_sha256=FOURTH_SCORER_SHA,
                   paired_registration_sha256=PREREG_SHA, test_freeze_sha256=sha(args.freeze),
                   overlap_audit_sha256=frozen["overlap_sha256"], selection_receipt_sha256=sha(args.candidate / "selection.json"),
                   training_archive_sha256=i["data_sha256"], training_inputs_receipt_sha256=sha(args.training_inputs),
                   training_code_sha256=i["code_sha256"], parent_training_code_sha256=i["parent_code_sha256"],
                   expansion_code_sha256=i["expansion_code_sha256"], views_code_sha256=i["views_code_sha256"],
                   fitting_packer_sha256=PACKER_SHA, development_membership_sha256=i["development_membership_sha256"],
                   sample_schedule_sha256_by_arm=i["sample_schedule_sha256_by_arm"],
                   shared_website_score_sha256=sha(cohort / "website-score.json"))
    for entry in (result, decision):
        entry.update(binding)
    decision.update(selected_recipe=selected["selected"], checkpoint_sha256=selected["checkpoint_sha256"])
    previous.save_scores(output, {"five-chord-score.json": result, "website-score.json": control, "release-decision.json": decision})
    decisions = {"paired_crops": "release-decision.json", "broader_guitarist_fit": "diversity/release-decision.json"}
    summary = dict(paired_registration_sha256=PREREG_SHA, test_freeze_sha256=sha(args.freeze),
                   archive_sha256=frozen["archive_sha256"], manifest_sha256=frozen["manifest_sha256"],
                   cohort_count=1, models_compared=2, distinct_performers=len({p for p, _ in holds}),
                   primary_holds=result["primary"]["total"], secondary_holds=result["replication"]["total"],
                   control_holds=result["controls"]["total"], cutoff=original.CUTOFF,
                   measure="A success is the correct named chord on a target hold or a rejected named-focus guess on a control.",
                   by_model={k: {"release_decision": name, "sha256": sha(cohort / name),
                                  "decision": read(cohort / name)["requirements"]} for k, name in decisions.items()},
                   selection_sha256={"paired_crops": sha(args.paired_candidate / "selection.json"),
                                     "broader_guitarist_fit": sha(args.candidate / "selection.json")},
                   paired_crops_vs_broader_fit=paired_counts(wide, result),
                   paired_crops_vs_website=paired_counts(wide, website), broader_fit_vs_website=paired_counts(result, website),
                   website_score_sha256=sha(cohort / "website-score.json"),
                   interpretation="The models share the same scored participants and holds. Each release decision is a comparison with the original website on this one cohort.")
    previous.save_scores(cohort, {"paired-model-comparison.json": summary})
    print(json.dumps(decision, indent=2))
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "scratch/five_confirmation_views/five-chord-confirmation.zip")
    cli.add_argument("--freeze", type=Path, default=REGISTRY / "freeze.json")
    cli.add_argument("--paired-candidate", type=Path, required=True)
    cli.add_argument("--candidate", type=Path, required=True)
    cli.add_argument("--website", type=Path, default=ROOT / "web")
    cli.add_argument("--training-archive", type=Path, default=pack.OUTPUT)
    cli.add_argument("--training-inputs", type=Path, default=pack.RECEIPT)
    cli.add_argument("--paired-training-archive", type=Path, default=pack.BASE)
    cli.add_argument("--paired-training-inputs", type=Path, default=ROOT / "results/five_shapes_2026_12_04/inputs.json")
    main(cli.parse_args())
