"""Build the pinned control, scoring code and release rule for the last Colab cell."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "results/award_training_2026_12_03"


def main():
    model = json.loads((ROOT / "web/model.json").read_bytes())
    registration = json.loads((TRAIN / "preregistration.json").read_bytes())
    control = ROOT / "web" / model["file"]
    if hashlib.sha256(control.read_bytes()).hexdigest() != registration["deployed_sha256"]:
        raise ValueError("Only the preregistered website control belongs in this evaluation.")
    files = [control, ROOT / "web/model.json", ROOT / "colab/score_frozen_test.py",
             ROOT / "colab/ten_chord_study.py", ROOT / "supervised_model.py", TRAIN / "preregistration.json"]
    output = ROOT / "scratch/award_train/fret-score-support.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w") as archive:
        for file in files:
            entry = zipfile.ZipInfo(file.relative_to(ROOT).as_posix(), date_time=(2026,12,3,0,0,0))
            archive.writestr(entry, file.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    study = ROOT / "scratch/award_test/full_test_private.zip"
    result = {key: {"name": name, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
              for key, name, file in [("support",output.name,output),
                                      ("evaluation","fret-60-holds-private-evaluation.zip",study)]}
    (TRAIN / "evaluation_inputs.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
