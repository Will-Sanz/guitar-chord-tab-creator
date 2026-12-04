"""Verify the registered diversity fit, then finish an interrupted browser export."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import zipfile

import five_chord_diversity as study
import recover_five_export as recovery


def verify_run(data, output):
    base = study.base
    selected = json.loads((output / "selection.json").read_bytes())
    protocol = json.loads((output / "protocol.json").read_bytes())
    arm, identity = selected["selected"], selected["identity"]
    if (arm not in study.ARMS or protocol["identity"] != identity or protocol["diversity_study"] != study.STUDY or
            identity["data_sha256"] != study.DATA_SHA or base.sha(data) != study.DATA_SHA):
        raise ValueError("The selected archive or fit is outside the registered diversity study.")
    scripts = {"code_sha256": study, "views_code_sha256": study.views, "parent_code_sha256": base,
               "expansion_code_sha256": study.expanded}
    if any(identity[k] != base.sha(module.__file__) for k, module in scripts.items()):
        raise ValueError("A registered training script differs.")
    with zipfile.ZipFile(data) as z:
        prep, rows = (json.loads(z.read(n)) for n in ("preparation.json", "rows.json"))
    for r in rows:
        if r["chord"] == "other":
            r["chord"] = "unknown"
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "validation"]
    old = study.check_membership(train, dev, prep)
    schedules, counts = study.matched_schedules(train, old)
    schedule_shas = {name: study.sha_bytes(arr.tobytes()) for name, arr in schedules.items()}
    if (identity["development_membership_sha256"] != study.DEV_SHA or identity["sample_schedule_sha256_by_arm"] != schedule_shas or
            protocol["focused_pool_holds_by_player"] != counts or selected["validation"]["total"] != 31 or
            selected["validation"]["other_total"] != 18 or selected["independent_test_used_for_selection"]):
        raise ValueError("The selected fit has a different sampling plan or development membership.")
    for name in study.ARMS:
        folder = output / name
        record = json.loads((folder / "result.json").read_bytes())
        if (record["name"] != name or record["identity"] != identity or record["sample_schedule_sha256"] != schedule_shas[name] or
                base.sha(folder / "best.pt") != record["checkpoint_sha256"] or record["inner_recipe"] != "wide-only-control"):
            raise ValueError(f"The fitted arm differs: {name}")
        if arm == name and (record["validation"] != selected["validation"] or selected["checkpoint_sha256"] != record["checkpoint_sha256"]):
            raise ValueError("The exported arm and its selected result differ.")
    return arm


def complete(data, output):
    arm = verify_run(data, output)
    with TemporaryDirectory(prefix="five-diversity-parity-") as temp:
        stage = Path(temp)
        (stage / arm).mkdir()
        for name in ("selection.json", f"{arm}/result.json", f"{arm}/best.pt"):
            (stage / name).symlink_to((output / name).resolve())
        recovery.complete(data, stage)
        metadata = json.loads((stage / "model.json").read_bytes())
        if metadata["validation_hold_decisions_matched"] != 49:
            raise ValueError("The exported model must reproduce every registered development hold.")
        metadata["diversity_export_verification_sha256"] = study.base.sha(__file__)
        study.base.save_json(stage / "model.json", metadata)
        names = (metadata["file"], "onnx-validation.json", "model.json")
        for name in names:
            target = output / name
            if target.exists() and study.base.sha(target) != study.base.sha(stage / name):
                raise ValueError(f"Existing export differs; preserved {target.name}.")
        for name in names:
            target = output / name
            if not target.exists():
                partial = target.with_name(target.name + ".diversity-partial")
                shutil.copyfile(stage / name, partial)
                partial.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diversity", action="store_true", required=True, help="Verify the fifth study's registered sample schedules.")
    args = parser.parse_args()
    complete(args.data, args.output)
