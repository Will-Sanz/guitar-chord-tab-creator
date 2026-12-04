"""Complete a Colab ONNX export after numeric parity fails on logits alone."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np
import onnx
import onnxruntime
import torch

import five_chord_study as base
from five_chord_extension import AuxiliaryModel


def registered_view_rows(data, output, selected, train, original_dev):
    import five_chord_views as views

    protocol = json.loads((output / "protocol.json").read_bytes())
    identity = selected["identity"]
    with zipfile.ZipFile(data) as archive:
        archived = json.loads(archive.read("preparation.json"))
    fitting, development, split = views.repartition(train, original_dev, archived)
    steps = max(36, min(60, math.ceil(len(fitting) / views.BATCH)))
    schedule = views.sample_schedule(fitting, steps)
    if (protocol["identity"] != identity or protocol.get("view_study") != views.STUDY or
            protocol.get("effective_split") != split or identity["effective_split_sha256"] != split["membership_sha256"] or
            identity["data_sha256"] != views.DATA_SHA or identity["code_sha256"] != base.sha(views.__file__) or identity["steps"] != steps or
            identity["sample_schedule_sha256"] != hashlib.sha256(schedule.tobytes()).hexdigest() or
            split["development_target_holds"] != selected["validation"]["total"] or
            split["development_control_holds"] != selected["validation"]["other_total"]):
        raise ValueError("The selected paired-view fit or its registered development split differs.")
    return development


@torch.inference_mode()
def complete(data, output, views=False):
    selected = json.loads((output / "selection.json").read_bytes())
    arm = selected["selected"]
    result = json.loads((output / arm / "result.json").read_bytes())
    weights = output / arm / "best.pt"
    if (base.sha(data) != selected["identity"]["data_sha256"] or
            base.sha(weights) != selected["checkpoint_sha256"] or result["validation"] != selected["validation"]):
        raise ValueError("The selected data or trained checkpoint differs from the Colab receipt.")
    if views != ("effective_split_sha256" in selected["identity"]):
        raise ValueError("Use --views for the registered tight/wide study only.")
    if views and result["identity"] != selected["identity"]:
        raise ValueError("The selected arm belongs to a different paired-view study.")

    torch.set_num_threads(2)
    mode = result["normalization"]
    model = AuxiliaryModel(mode) if result.get("auxiliary") else base.PlayerModel(mode, True)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    reference = base.BrowserOutputs(model).eval()
    train, rows, images, _ = base.load_pairs(data)
    if views:
        rows = registered_view_rows(data, output, selected, train, rows)
    key = "file" if result["crop"] == "hand" else "fretboard_file"
    usable = [i for i, row in enumerate(rows) if row.get("fretboard_file")]
    sample = base.browser_input([images[rows[usable[0]][key]]], "cpu")
    temp = output / ("five-chords.views-recovery.partial.onnx" if views else "five-chords.partial.onnx")
    torch.onnx.export(reference, sample, temp, opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["logits", "probabilities"],
                      dynamic_axes={name: {0: "batch"} for name in ("input", "logits", "probabilities")})
    onnx.checker.check_model(str(temp))
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    session = onnxruntime.InferenceSession(str(temp), sess_options=options, providers=["CPUExecutionProvider"])
    probabilities = [None] * len(rows)
    maximum_logits = maximum_prob = 0.0
    for start in range(0, len(usable), base.BATCH):
        indices = usable[start:start + base.BATCH]
        x = base.browser_input([images[rows[i][key]] for i in indices], "cpu")
        observed_logits, observed_prob = session.run(["logits", "probabilities"], {"input": x.numpy()})
        reference_logits, reference_prob = reference(x)
        if views and not all(np.isfinite(field).all() for field in
                             (observed_logits, observed_prob, reference_logits.numpy(), reference_prob.numpy())):
            raise RuntimeError("The paired-views ONNX or its reference returned non-finite values.")
        maximum_logits = max(maximum_logits, float(np.max(np.abs(observed_logits - reference_logits.numpy()))))
        maximum_prob = max(maximum_prob, float(np.max(np.abs(observed_prob - reference_prob.numpy()))))
        for i, row in zip(indices, observed_prob, strict=True):
            probabilities[i] = row
    if not (maximum_logits <= .003 and maximum_prob <= .0004):
        raise RuntimeError(f"ONNX precision across the replay differs by {maximum_logits:g} logits and {maximum_prob:g} probability.")
    replay = base.grouped(rows, probabilities)
    def decisions(scores):
        return [(h["player"], h["hold"], h["truth"], h["predicted"]) for h in scores["holds"]]
    if decisions(replay) != decisions(selected["validation"]):
        raise RuntimeError("The ONNX graph changed a development hold prediction.")

    digest = base.sha(temp)
    final = output / f"five-chords-{digest[:10]}.onnx"
    meta = dict(file=final.name, onnx_sha256=digest, checkpoint_sha256=selected["checkpoint_sha256"],
                name="Five open chords / MobileNetV2", profile="five_chords", labels=base.LABELS,
                cutoff=base.CUTOFF, opset=17, input="input", input_layout="NCHW, ImageNet-normalized RGB, 224 square",
                crop=result["crop"], normalization=mode, outputs=["logits", "probabilities"],
                explicit_other_supervision=True, verification_frames=len(usable),
                validation_hold_decisions_matched=len(replay["holds"]), maximum_probability_difference=maximum_prob,
                maximum_logit_difference=maximum_logits, export_verification_sha256=base.sha(__file__))
    records = [(output / "onnx-validation.json", replay), (output / "model.json", meta)]
    if views:
        if final.exists() and base.sha(final) != digest:
            raise ValueError("A different ONNX file already uses this path.")
        for path, value in records:
            if path.exists() and json.loads(path.read_bytes()) != value:
                raise ValueError(f"Existing export receipt differs; preserved {path.name}.")
    if views and final.exists():
        temp.unlink()
    else:
        temp.replace(final)
    for path, value in records:
        if not views or not path.exists():
            base.save_json(path, value)
    print(json.dumps({k: meta[k] for k in ("file", "onnx_sha256", "validation_hold_decisions_matched",
                                            "maximum_probability_difference", "maximum_logit_difference")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views", action="store_true",
                        help="Replay the registered five-guitarist development split for the paired-view study.")
    args = parser.parse_args()
    complete(args.data, args.output, args.views)
