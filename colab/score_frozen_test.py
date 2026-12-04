"""Score fixed model files on the predeclared 60 holds. This performs inference only."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from colab.ten_chord_study import LABELS, network, ranking
from supervised_model import normalized, sha256

TEST = ROOT/"results/award_test_2026_12_03"
TRAIN = ROOT/"results/award_training_2026_12_03"
SOURCE = ROOT/"scratch/award_test/frozen"
NAMES = {"UCLvXPtVg7oX9MgqtS8OQkTw":"Paul Burke","UCHXRI5tkKvRuHIEBIJujmvA":"Jim Snedeker",
         "UCPaFLuppmN6jPfMVzOn85FA":"NF studio"}


def summarize(rows, probabilities, order):
    groups=defaultdict(list)
    for i,row in enumerate(rows):
        groups[row["player"],row["hold"],row["chord"]].append(i)
    pairs=Counter((p,c) for p,_,c in groups)
    if set(pairs)!={(p,c) for p in NAMES for c in LABELS[:-1]} or set(pairs.values())!={2}:
        raise ValueError("The full test must include two holds per performer and chord")
    if probabilities.shape!=(len(rows),len(order)) or not np.isfinite(probabilities).all():
        raise ValueError("Incomplete prediction matrix")
    calls=[]
    for (player,hold,truth),ix in sorted(groups.items()):
        if len(ix)!=5:
            raise ValueError("Each chord hold has five sampled frames")
        p=probabilities[ix].mean(0)
        pred=order[int(p.argmax())] if p.max()>=.4 else "unknown"
        calls.append(dict(performer=NAMES[player],player=player,hold=hold,truth=truth,
                          predicted=pred,max_probability=float(p.max()),frames=len(ix)))
    def counts(part):
        by_chord=defaultdict(lambda:[0,0]);by_player=defaultdict(lambda:[0,0])
        for x in part:
            for counter,key in [(by_chord,x["truth"]),(by_player,x["performer"])]:
                counter[key][0]+=int(x["truth"]==x["predicted"]);counter[key][1]+=1
        correct=sum(a for a,_ in by_chord.values())
        return dict(correct=correct,total=len(part),accuracy=correct/len(part),
                    by_chord=dict(by_chord),by_player=dict(by_player))
    return dict(ten_chords=counts(calls),original_nine=counts([a for a in calls if a["truth"]!="Bm"]),holds=calls)


def registered_candidate(selected_dir, registry):
    selection = json.loads((selected_dir / "selection.json").read_bytes())
    expected = registry["code_sha256"] + "." + registry["archive_sha256"]
    recipe = selection["selected"]
    if (selection["identity"] != expected or selection["independent_test_used_for_selection"]
            or recipe not in registry["recipes"]):
        raise ValueError("Checkpoint selection differs from the registered experiment")
    receipts = []
    for name in registry["recipes"]:
        receipt = json.loads((selected_dir / (name + ".json")).read_bytes())
        if (receipt["identity"] != expected or receipt["recipe"] != name
                or len(receipt["history"]) != 18 or receipt["hardware"]["provider"] != "Google Colab"):
            raise ValueError("Both registered Colab runs must finish before scoring")
        receipts.append(receipt)
    winner = max(receipts, key=lambda record: ranking(record["validation"]))
    if winner["recipe"] != recipe or winner["weights_sha256"] != selection["weights_sha256"]:
        raise ValueError("Selection does not reproduce the frozen validation ranking")
    path = selected_dir / (recipe + ".pt")
    if sha256(path) != selection["weights_sha256"]:
        raise ValueError("Candidate bytes differ from the selection receipt")
    return selection, path


def frozen_fields(registry):
    freeze = json.loads((TEST / "freeze.json").read_bytes())
    if registry["test_manifest_sha256"] != freeze["manifest_sha256"]:
        raise ValueError("Unexpected final-test manifest")
    for file, key in [(SOURCE / "fields.npy", "fields_npy_sha256"),
                      (SOURCE / "rows.json", "rows_json_sha256"),
                      (TEST / "manifest.json", "manifest_sha256")]:
        if sha256(file) != freeze[key]:
            raise ValueError("Final-test inputs changed")
    rows = json.loads((SOURCE / "rows.json").read_bytes())
    fields = np.load(SOURCE / "fields.npy", allow_pickle=False)
    if fields.shape != (300, 224, 224, 3) or len(rows) != 300:
        raise ValueError("Unexpected final-test dimensions")
    for image, row in zip(fields, rows, strict=True):
        if hashlib.sha256(image.tobytes()).hexdigest() != row["sha256"]:
            raise ValueError("An evaluation crop changed")
    return rows, fields


def onnx_logits(path, fields):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    # Both the existing route and the exported candidate accept variable batch sizes.
    return np.concatenate([session.run(["logits"], {"input":normalized(fields[i:i+16])})[0]
                           for i in range(0, len(fields), 16)])


def score(rows, logits, labels, name, weights_hash, manifest_hash):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    result = summarize(rows, e/e.sum(axis=1, keepdims=True), labels)
    result.update(model=name, weights_sha256=weights_hash, manifest_sha256=manifest_hash,
                  cutoff=.4, scoring="mean probabilities over all five preselected frames per hold")
    return result


def write_receipt(path, value):
    if path.exists():
        if json.loads(path.read_bytes()) != value:
            raise ValueError(f"An existing receipt differs at {path.name}")
        return
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def export_browser(model, selection, fields, native_logits, rows, destination):
    import onnx
    destination.mkdir(parents=True, exist_ok=True)
    file = destination / ("fret-ten-" + selection["weights_sha256"][:12] + ".onnx")
    temp = file.with_suffix(".partial.onnx")
    with torch.inference_mode():
        torch.onnx.export(model, torch.zeros(1,3,224,224), str(temp), input_names=["input"],
                          output_names=["logits"], dynamic_axes={"input":{0:"batch"},"logits":{0:"batch"}},
                          opset_version=17, dynamo=False)
    onnx.checker.check_model(str(temp))
    exported = onnx_logits(temp, fields)
    np.testing.assert_allclose(exported, native_logits, atol=1e-3, rtol=1e-3)
    def calls(logits):
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1,keepdims=True)
        frames = np.where(probs.max(1) >= .4, probs.argmax(1), LABELS.index("unknown"))
        holds = [h["predicted"] for h in summarize(rows, probs, LABELS)["holds"]]
        return frames.tolist(), holds
    if calls(native_logits) != calls(exported):
        raise ValueError("ONNX changed a frozen frame or hold decision")
    temp.replace(file)
    metadata = dict(file=file.name, onnx_sha256=sha256(file), checkpoint_sha256=selection["weights_sha256"],
                    labels=LABELS, name="Ten chords / guitar-trained MobileNetV2", profile="ten_mobilenet",
                    export_is_training_iteration=False, opset=17, verification_inputs=len(fields),
                    maximum_logit_difference=float(np.max(np.abs(exported-native_logits))))
    write_receipt(destination / "model.json", metadata)
    return metadata["onnx_sha256"]


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--selected-dir", type=Path, required=True, help="Completed and frozen Colab run directory")
    args.add_argument("--output-dir", type=Path, default=TEST, help="Where to save the paired score receipts")
    opt = args.parse_args()
    registry = json.loads((TRAIN / "preregistration.json").read_bytes())
    selection, checkpoint = registered_candidate(opt.selected_dir, registry)
    info = json.loads((ROOT / "web/model.json").read_bytes())
    baseline_path = ROOT / "web" / info["file"]
    if sha256(baseline_path) != registry["deployed_sha256"]:
        raise ValueError("Website model differs from the registered control")
    rows, fields = frozen_fields(registry)
    torch.set_num_threads(2)
    model = network()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    with torch.inference_mode():
        logits = np.concatenate([model(torch.from_numpy(normalized(fields[i:i+16]))).numpy()
                                 for i in range(0, len(fields), 16)])
    manifest = registry["test_manifest_sha256"]
    candidate = score(rows, logits, LABELS, selection["selected"], selection["weights_sha256"], manifest)
    baseline = score(rows, onnx_logits(baseline_path, fields), info["labels"], "website-baseline",
                     registry["deployed_sha256"], manifest)
    opt.output_dir.mkdir(parents=True,exist_ok=True)
    for record in [baseline, candidate]:
        write_receipt(opt.output_dir / (record["model"] + "-score.json"), record)
        print(record["model"], {k: (record[k]["correct"],record[k]["total"]) for k in ["original_nine","ten_chords"]})
    passed = (candidate["ten_chords"]["correct"] >= registry["independent_test"]["full_target_correct"]
              and candidate["original_nine"]["correct"] >= baseline["original_nine"]["correct"])
    decision = dict(candidate=selection["selected"], checkpoint_sha256=selection["weights_sha256"],
                    full_correct=candidate["ten_chords"]["correct"], full_total=60,
                    core_correct=candidate["original_nine"]["correct"], core_total=54,
                    control_full_correct=baseline["ten_chords"]["correct"],
                    control_core_correct=baseline["original_nine"]["correct"],
                    eligible_for_browser_release=passed, manifest_sha256=manifest)
    if passed:
        decision["verified_onnx_sha256"] = export_browser(model, selection, fields, logits, rows, opt.output_dir / "browser")
    write_receipt(opt.output_dir / "release-decision.json", decision)
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
