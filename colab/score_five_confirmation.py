"""Evaluate a development-selected five-chord model on a separately frozen set of guitarists."""
import argparse
import ast
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import score_five_confirmation_v1 as original
else:
    import score_five_confirmation_v1 as original

read, release, sha256, summarize = original.read, original.release, original.sha256, original.summarize

ROOT = original.ROOT
FIRST = ROOT / "results/five_confirmation_2026_12_04"
FIRST_MANIFEST = "c513502a415dde1bac69e25d02c784b85ee831740b7f7b38bb03ea6d16b2e46b"
FIRST_SCORER = "9c7a31a18b334565c2e8fb35df154dfeec5127031630ae9c8106c61bf4647629"
INITIAL_WEIGHTS = "49d8476632c5544f9d6bd430b83706ce8a8effedc474a1475536106ee835d8fc"
PRIOR_TESTS = (ROOT / "results/award_test_2026_12_03/manifest.json",
               ROOT / "results/award_confirmation_2026_12_03/manifest.json", FIRST / "manifest.json")
EXPANDED_TEST = ROOT / "results/five_confirmation_more_2026_12_04/manifest.json"
COMPARISON_FIELDS = ("correct", "total", "macro_recall", "nll", "other_false_accepts", "other_total")


def matches_source(path, digest):
    # Colab's %%writefile can add a trailing newline to the registered source.
    body = path.read_bytes().rstrip(b"\n")
    return digest in {original.file_hash(body + ending) for ending in (b"", b"\n", b"\n\n")}


def training_plan(training_code):
    # Read these declarations without loading the GPU training stack into the scorer.
    declarations = ast.parse(training_code.read_text()).body
    constants = {target.id: ast.literal_eval(statement.value) for statement in declarations
                 if isinstance(statement, ast.Assign) for target in statement.targets
                 if isinstance(target, ast.Name) and target.id in ("ARMS", "EPOCHS")}
    if set(constants) != {"ARMS", "EPOCHS"} or not isinstance(constants["EPOCHS"], int) or constants["EPOCHS"] < 1:
        raise ValueError("The training source needs a literal arm grid and positive epoch count.")
    imports_expansion = any(
        isinstance(stmt, ast.ImportFrom) and stmt.module == "five_chord_extension" or
        isinstance(stmt, ast.Import) and any(m.name == "five_chord_extension" for m in stmt.names)
        for stmt in declarations)
    return {name: list(spec) for name, spec in constants["ARMS"].items()}, constants["EPOCHS"], imports_expansion


def development_rank(score):
    """The expanded trainer selects on recall and the rate of unsupported decisions."""
    false_rate = score["other_false_accepts"] / max(1, score["other_total"])
    recall = score["macro_recall"]
    return round(recall - .30 * false_rate, 9), recall, -false_rate, -score["nll"]


def extension_files(candidate, website, training_inputs, training_code):
    selected, protocol = [read(candidate / name) for name in ("selection.json", "protocol.json")]
    meta, baseline = read(candidate / "model.json"), read(website / "model.json")
    inputs = read(training_inputs)
    identity = selected["identity"]
    labels = original.FOCUS + ["unknown"]
    arms, epochs, uses_expansion = training_plan(training_code)
    expansion_digest = identity.get("expansion_code_sha256")
    if (protocol["identity"] != identity or protocol["hardware"] != selected["hardware"] or
            protocol["heldout_test_loaded"] is not False or selected["independent_test_used_for_selection"] is not False or
            selected["hardware"]["provider"] != "Google Colab" or selected["hardware"]["device"] != "cuda" or
            identity["initial_weights_sha256"] != INITIAL_WEIGHTS or identity["data_sha256"] != inputs["archive_sha256"] or
            not matches_source(training_code, identity["code_sha256"]) or
            not matches_source(training_code.with_name("five_chord_study.py"), identity["parent_code_sha256"]) or
            identity["epochs"] != epochs or uses_expansion != bool(expansion_digest) or
            expansion_digest and not matches_source(training_code.with_name("five_chord_extension.py"), expansion_digest) or
            identity["labels"] != labels or identity["cutoff"] != original.CUTOFF):
        raise ValueError("Training archive, trainer, parent module, hardware or selection protocol differs.")

    comparison = selected["comparison"]
    if protocol["arms"] != arms or [r["name"] for r in comparison] != list(arms) or not comparison:
        raise ValueError("Missing or reordered registered training arms.")
    if uses_expansion:
        groups = protocol["matched_groups"]
        cameras = {(g["player"], g["source"], g["camera"]) for g in groups}
        if (len(cameras) != len(groups) or len(cameras) < 4 or
                any(set(g["holds"]) != {"E", "Em", "Am"} or min(g["holds"].values()) < 1 for g in groups)):
            raise ValueError("Matched training must identify four or more cameras with all three shapes.")
    winner = max(comparison, key=development_rank)
    if winner["name"] != selected["selected"] or winner["epoch"] != selected["epoch"]:
        raise ValueError("Candidate was not the development winner under the expanded training rule.")
    for row in comparison:
        name = row["name"]
        if Path(name).name != name:
            raise ValueError("Invalid training arm name.")
        result = read(candidate / name / "result.json")
        history = result["history"]
        best_epoch = max(history, key=development_rank) if history else {}
        if (result["identity"] != identity or result["name"] != name or result["epoch"] != row["epoch"] or
                any(result["validation"][k] != row[k] for k in COMPARISON_FIELDS) or
                result["normalization"] != arms[name][0] or result["crop"] != "fretboard" or
                result["auxiliary"] is not arms[name][3] or result["mirrored"] is not arms[name][4] or
                (uses_expansion and result.get("matched_batch") is not (name == "matched-camera-shapes")) or
                [s["epoch"] for s in history] != list(range(1, identity["epochs"] + 1)) or
                best_epoch.get("epoch") != row["epoch"] or best_epoch["validation_correct"] != row["correct"] or
                best_epoch["validation_total"] != row["total"] or
                any(best_epoch[k] != row[k] for k in COMPARISON_FIELDS[2:])):
            raise ValueError(f"Saved arm or selected epoch differs from development measurements: {name}")
        if name == winner["name"] and (result["validation"] != selected["validation"] or
                result["checkpoint_sha256"] != selected["checkpoint_sha256"] or
                result["crop"] != meta["crop"] or result["normalization"] != meta["normalization"]):
            raise ValueError("Exported crop, normalization or winning checkpoint differs from the selected fit.")

    onnx_dev = read(candidate / "onnx-validation.json")
    native_holds = selected["validation"]["holds"]
    def calls(holds):
        return [(h["player"], h["hold"], h["truth"], h["predicted"]) for h in holds]
    if (calls(onnx_dev["holds"]) != calls(native_holds) or meta["validation_hold_decisions_matched"] != len(native_holds) or
            meta["labels"] != labels or meta["cutoff"] != original.CUTOFF or
            meta["checkpoint_sha256"] != selected["checkpoint_sha256"] or
            not meta["explicit_other_supervision"] or not selected["explicit_other_supervision"]):
        raise ValueError("The browser export differs from the development-selected model.")
    for folder, info in ((candidate, meta), (website, baseline)):
        filename = info["file"]
        if Path(filename).name != filename or not filename.endswith(".onnx") or sha256(folder / filename) != info["onnx_sha256"]:
            raise ValueError("ONNX file differs from its recorded digest.")
    if baseline["onnx_sha256"] != original.CONTROL_SHA or baseline["labels"] != original.CONTROL_LABELS:
        raise ValueError("Website is not the registered nine-chord control.")
    return selected, meta, baseline, inputs


def verify_separation(holds, freeze_path, training, selected, prior_tests=PRIOR_TESTS):
    manifest = read(freeze_path.parent / "manifest.json")
    design = read(freeze_path.parent / "design.json")
    people = {p["player"]: p["name"] for p in design["performers"]}
    test_sources = {s["id"]: s for s in manifest["sources"]}
    if (people != manifest["people"] or set(people) != {p for p, _ in holds} or
            any(test_sources[h["source"]]["player"] != h["player"] for h in holds.values())):
        raise ValueError("Sources or performers differ from the registered cohort.")
    test_ids = set(people) | set(people.values()) | {s["channel_id"] for s in test_sources.values() if s.get("channel_id")}
    seen_ids = {h["player"] for h in selected["validation"]["holds"]}
    for key in ("training_players", "development_players", "player_aliases"):
        seen_ids.update(training.get(key, []))
    for part in training.get("counts", {}).get("train", {}).values():
        seen_ids.update(part.get("identified_video_players", []))
    seen_sources = set(training.get("training_sources", [])) | set(training.get("development_sources", []))
    for record in prior_tests:
        prior = read(record)
        seen_ids.update(prior.get("people", prior.get("players", {})))
        seen_ids.update(prior.get("people", prior.get("players", {})).values())
        seen_sources.update(s["id"] for s in prior["sources"])
    if not training.get("training_players") or not training.get("training_sources"):
        raise ValueError("An expanded input receipt must identify its training players and sources.")
    if test_ids & seen_ids or set(test_sources) & seen_sources:
        raise ValueError("A new test identity or recording already appears in training, development or a previous test.")


def save_scores(output, records):
    output.mkdir(parents=True, exist_ok=True)
    for name, value in records.items():
        path = output / name
        if path.exists() and read(path) != value:
            raise ValueError(f"A different score already exists at {path}.")
    # A reader sees the release decision only after the two immutable prediction files are complete.
    with TemporaryDirectory(dir=output) as tmp:
        for name, value in records.items():
            staged = Path(tmp) / name
            staged.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")
            try:
                os.link(staged, output / name)
            except FileExistsError:
                if read(output / name) != value:
                    raise ValueError(f"Different results were concurrently written at {output / name}.")


def main(data, freeze_path, candidate, website, output, training_inputs=None, training_code=None):
    if sha256(original.__file__) != FIRST_SCORER:
        raise ValueError("The original frozen scoring engine differs from its published hash.")
    if (training_inputs is None) != (training_code is None):
        raise ValueError("Supply both the expanded training input receipt and its training source.")
    if training_inputs is None:
        if read(freeze_path)["manifest_sha256"] != FIRST_MANIFEST:
            raise ValueError("A new confirmation must specify its training inputs and code.")
        return original.main(data, freeze_path, candidate, website, output)

    f = read(freeze_path)
    if f["manifest_sha256"] == FIRST_MANIFEST or output.resolve() == FIRST.resolve():
        raise ValueError("A follow-up needs a new frozen cohort and a separate output directory.")
    selected, meta, website_meta, inputs = extension_files(candidate, website, training_inputs, training_code)
    f, holds, groups, rows, images = original.frozen(data, freeze_path)
    expansion_digest = selected["identity"].get("expansion_code_sha256")
    prior_tests = (*PRIOR_TESTS, EXPANDED_TEST) if expansion_digest else PRIOR_TESTS
    verify_separation(holds, freeze_path, inputs, selected, prior_tests)
    a = original.score(images, meta, candidate, meta["crop"], True, f, holds, groups, rows)
    b = original.score(images, website_meta, website, "hand", False, f, holds, groups, rows)
    decision = release(a, b)
    identity = selected["identity"]
    binding = dict(scorer_sha256=sha256(__file__), scoring_engine_sha256=FIRST_SCORER,
                   training_inputs_receipt_sha256=sha256(training_inputs), training_archive_sha256=identity["data_sha256"],
                   training_code_sha256=identity["code_sha256"], parent_training_code_sha256=identity["parent_code_sha256"],
                   selection_receipt_sha256=sha256(candidate / "selection.json"), test_freeze_sha256=sha256(freeze_path))
    if expansion_digest:
        binding["expansion_code_sha256"] = expansion_digest
        binding["previous_confirmation_manifest_sha256"] = sha256(EXPANDED_TEST)
    for record in (a, b, decision):
        record.update(binding)
    decision.update(selected_recipe=selected["selected"], checkpoint_sha256=selected["checkpoint_sha256"])
    save_scores(output, {"five-chord-score.json": a, "website-score.json": b, "release-decision.json": decision})
    print(json.dumps(decision, indent=2))
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, default=FIRST / "freeze.json")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--website", type=Path, default=ROOT / "web")
    parser.add_argument("--output", type=Path, help="Write the paired scores next to the freeze by default.")
    parser.add_argument("--training-inputs", type=Path, help="The expanded corpus inputs.json.")
    parser.add_argument("--training-code", type=Path, help="The exact Colab trainer, beside its five_chord_study.py parent.")
    args = parser.parse_args()
    main(args.data, args.freeze, args.candidate, args.website, args.output or args.freeze.parent,
         args.training_inputs, args.training_code)
