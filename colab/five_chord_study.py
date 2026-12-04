"""Fit and compare five-chord MobileNetV2 recipes on a hosted Colab GPU."""
import argparse
import hashlib
import io
import json
import math
import os
import platform
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision
from torchvision import transforms
from torchvision.models import mobilenet_v2

CHORDS = ["C", "D", "E", "Em", "G"]
LABELS = CHORDS + ["unknown"]
OLD = ["G", "C", "D", "A", "E", "Em", "Am", "Dm", "unknown"]
WARM_SHA = "49d8476632c5544f9d6bd430b83706ce8a8effedc474a1475536106ee835d8fc"
ARMS = [(crop, mode) for crop in ("hand", "fretboard") for mode in ("standard", "center")]
MEAN, STD = (.485, .456, .406), (.229, .224, .225)
SEED, EPOCHS, STEPS, BATCH, CUTOFF = 581, 12, 32, 32, .40
UNKNOWN = LABELS.index("unknown")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    temp = path.with_suffix(".partial.json")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save_pt(path, value):
    temp = path.with_suffix(".partial.pt")
    torch.save(value, temp)
    temp.replace(path)


def hosted_gpu():
    import google.colab
    if not torch.cuda.is_available() or platform.system() != "Linux" or not (
            os.getenv("COLAB_RELEASE_TAG") or os.getenv("COLAB_BACKEND_VERSION") or Path("/var/colab").exists()):
        raise RuntimeError("Connect this notebook to a Google-hosted Colab GPU.")
    return dict(provider="Google Colab", device="cuda", accelerator=torch.cuda.get_device_name(0),
                torch=str(torch.__version__), torchvision=str(torchvision.__version__), cuda=torch.version.cuda,
                started_utc=datetime.now(timezone.utc).isoformat())


def load_pairs(archive):
    # Read named members directly. Both crop arms use the same frames and the same held-out performers.
    with zipfile.ZipFile(archive) as z:
        if json.loads(z.read("labels.json")) != CHORDS:
            raise ValueError("Expected the fixed C, D, E, Em, G vocabulary.")
        rows = json.loads(z.read("rows.json"))
        if not rows or len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Invalid dataset archive.")
        hashes = {"train": set(), "validation": set()}
        people = {"train": set(), "validation": set()}
        seen_labels = {}
        images = {}
        for row in rows:
            split = row["split"]
            if split not in hashes:
                raise ValueError("Only training and validation rows may enter the fitting archive.")
            if row["chord"] in ("other", "unknown"):
                row["chord"] = "unknown"
            if row["chord"] not in LABELS:
                raise ValueError(f"Unexpected chord {row['chord']!r}")
            person, hold = row["player"], row["hold"]
            if not person or not hold or not row["source"]:
                raise ValueError("Every input needs a source, player grouping and hold.")
            if seen_labels.setdefault((person, hold), row["chord"]) != row["chord"]:
                raise ValueError(f"Conflicting labels in hold {hold}")
            people[split].add(person)
            for name_key, hash_key in (("file", "sha256"), ("fretboard_file", "fretboard_sha256")):
                name = row.get(name_key)
                if not name and name_key == "fretboard_file":
                    continue
                checksum = row[hash_key]
                if not name or not checksum:
                    raise ValueError(f"Missing image reference in {hold}")
                if name not in images:
                    encoded = z.read(name)
                    actual = hashlib.sha256(encoded).hexdigest()
                    with Image.open(io.BytesIO(encoded)) as im:
                        if im.size != (224, 224):
                            raise ValueError(f"Expected paired 224x224 crops; got {im.size} in {name}")
                        images[name] = (actual, np.asarray(im.convert("RGB")).copy())
                if images[name][0] != checksum:
                    raise ValueError(f"Image hash mismatch: {name}")
                hashes[split].add(checksum)
        if people["train"] & people["validation"] or hashes["train"] & hashes["validation"]:
            raise ValueError("Training and validation share a performer group or an image.")
    train = [r for r in rows if r["split"] == "train" and r.get("fretboard_file")]
    validation = [r for r in rows if r["split"] == "validation"]
    if not set(CHORDS) <= {r["chord"] for r in train} or not set(CHORDS) <= {r["chord"] for r in validation}:
        raise ValueError("Each of five named chords needs training and validation examples.")
    if not any(r.get("fretboard_file") for r in validation):
        raise ValueError("Every validation pair is missing.")
    summary = dict(all_rows=len(rows), paired_training_rows=len(train),
                   unmatched_training_rows=sum(r["split"] == "train" and not r.get("fretboard_file") for r in rows),
                   validation_rows=len(validation),
                   unmatched_validation_rows=sum(not r.get("fretboard_file") for r in validation),
                   groups={k: len(v) for k,v in people.items()},
                   paired_training_per_chord=dict(Counter(r["chord"] for r in train)),
                   validation_players=sorted(people["validation"]))
    return train, validation, {k: v[1] for k,v in images.items()}, summary


def balanced_weights(rows):
    players, holds, frames = defaultdict(set), defaultdict(set), Counter()
    for r in rows:
        chord, player, hold = r["chord"], r["player"], r["hold"]
        players[chord].add(player)
        holds[chord, player].add(hold)
        frames[chord, player, hold] += 1
    weights = np.array([1 / (len(players[r["chord"]]) * len(holds[r["chord"], r["player"]]) *
                            frames[r["chord"], r["player"], r["hold"]]) for r in rows])
    return weights / weights.sum()


def browser_input(images, device):
    x = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2).float() / 255.
    return (x - x.new_tensor(MEAN)[None, :, None, None]) / x.new_tensor(STD)[None, :, None, None]


class PlayerModel(torch.nn.Module):
    """Both paths accept the website's ImageNet-normalized, NCHW RGB tensor."""
    def __init__(self, mode, reject_class):
        super().__init__()
        self.network = mobilenet_v2(weights=None)
        self.network.classifier = torch.nn.Linear(self.network.last_channel, len(CHORDS) + int(reject_class))
        self.center = mode == "center"
        self.reject_class = reject_class
        self.register_buffer("rgb_mean", torch.tensor(MEAN)[None, :, None, None])
        self.register_buffer("rgb_std", torch.tensor(STD)[None, :, None, None])

    def forward(self, x):
        if self.center:
            rgb = x * self.rgb_std + self.rgb_mean
            x = rgb - rgb.mean(dim=(1, 2, 3), keepdim=True)
        logits = self.network(x)
        if not self.reject_class:
            # The UI reserves its last label for abstention. No absent negative class is learned.
            logits = torch.cat((logits, torch.full_like(logits[:, :1], -10000.)), dim=1)
        return logits


def initialize(path, mode, reject_class):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["metadata"]["labels"] != OLD:
        raise ValueError("Unexpected guitar checkpoint label order.")
    weights = dict(saved["state_dict"])
    ids = [OLD.index(c) for c in (LABELS if reject_class else CHORDS)]
    for key in ("classifier.weight", "classifier.bias"):
        weights[key] = weights[key][ids].clone()
    model = PlayerModel(mode, reject_class)
    model.network.load_state_dict(weights)
    return model


def grouped(rows, frame_probabilities):
    groups = defaultdict(list)
    for row, prob in zip(rows, frame_probabilities, strict=True):
        groups[row["player"], row["hold"], row["chord"]].append(prob)
    if not groups:
        raise ValueError("Empty evaluation.")
    counts = {chord: [0,0] for chord in CHORDS}
    by_player, matrix = defaultdict(lambda: [0,0]), np.zeros((6,6), dtype=int)
    calls, losses, forced = [], [], 0
    for (player, hold, truth), frame_probs in groups.items():
        complete = all(p is not None for p in frame_probs)
        if complete:
            probs = np.mean(frame_probs, axis=0)
            if probs.shape != (6,) or not np.isfinite(probs).all() or abs(probs.sum()-1.) > .0001:
                raise ValueError("Expected a six-entry probability vector.")
            confidence = float(probs.max())
            pred = LABELS[int(probs.argmax())] if confidence >= CUTOFF else "unknown"
        else:
            probs, confidence, pred = None, None, "unknown"
        matrix[LABELS.index(truth),LABELS.index(pred)] += 1
        if truth in CHORDS:
            counts[truth][0] += int(truth == pred)
            counts[truth][1] += 1
            by_player[player][0] += int(truth == pred)
            by_player[player][1] += 1
            forced += int(complete and CHORDS[int(probs[:5].argmax())] == truth)
            losses.append(-math.log(max(1e-12, float(probs[LABELS.index(truth)]) if complete else 0)))
        calls.append(dict(player=player, hold=hold, truth=truth, predicted=pred, confidence=confidence,
                          frames=len(frame_probs), usable_frames=sum(p is not None for p in frame_probs),
                          probabilities=probs.tolist() if complete else None))
    correct, total = sum(x[0] for x in counts.values()), sum(x[1] for x in counts.values())
    return dict(correct=correct,total=total,accuracy=correct/total,
                macro_recall=float(np.mean([a/b for a,b in counts.values() if b])),
                nll=float(np.mean(losses)), forced_five_correct=forced, per_chord=counts,
                per_player=dict(by_player), confusion=matrix.tolist(), labels=LABELS,
                other_false_accepts=int(matrix[UNKNOWN,:UNKNOWN].sum()),other_total=int(matrix[UNKNOWN,:].sum()),
                incomplete_holds=sum(x["usable_frames"] != x["frames"] for x in calls), holds=calls)


@torch.inference_mode()
def evaluate(model, rows, images, key, device):
    model.eval()
    predictions = [None] * len(rows)
    eligible = [i for i,r in enumerate(rows) if r.get("fretboard_file")]
    for start in range(0,len(eligible),BATCH):
        ids = eligible[start:start+BATCH]
        x = browser_input([images[rows[i][key]] for i in ids], device)
        values = model(x).softmax(1).cpu().numpy()
        for i, prob in zip(ids, values):
            predictions[i] = prob
    return grouped(rows, predictions)


def rank(scores):
    return scores["macro_recall"], -scores["nll"]


def fit(output, name, identity, weights, train, val, images, mode, crop, reject_class):
    folder = output / name
    folder.mkdir(exist_ok=True)
    result, best_path, resume = folder/"result.json", folder/"best.pt", folder/"resume.pt"
    if result.is_file():
        existing = json.loads(result.read_bytes())
        if existing["identity"] != identity or sha(best_path) != existing["checkpoint_sha256"]:
            raise ValueError(f"Saved {name} result differs from the current run.")
        return existing
    torch.manual_seed(SEED)
    model = initialize(weights, mode, reject_class).to("cuda")
    net = model.network
    optimizer = torch.optim.AdamW([{"params":net.features.parameters()},{"params":net.classifier.parameters()}],
                                  weight_decay=.001)
    key = "file" if crop == "hand" else "fretboard_file"
    target = np.asarray([LABELS.index(r["chord"]) for r in train])
    mass = balanced_weights(train)
    augment = transforms.Compose([
        transforms.RandomAffine(15, translate=(.05,.05), interpolation=transforms.InterpolationMode.BILINEAR,
                                fill=(124,116,104)),
        transforms.ColorJitter(brightness=.2, contrast=.2, saturation=.2)])
    history, best, best_weights = [], None, None
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError(f"Resume identity mismatch: {name}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best, best_weights = state["history"], state["best"], state["best_weights"]
        del state
    start_time = time.monotonic()
    for epoch in range(len(history)+1, EPOCHS+1):
        torch.manual_seed(SEED + epoch)
        rng = np.random.default_rng(SEED + epoch)
        first_trainable = len(net.features) if epoch <= 2 else 14 if epoch <= 5 else 0
        model.train()
        for i, block in enumerate(net.features):
            block.requires_grad_(i >= first_trainable)
            if i < first_trainable:
                block.eval()
        decay = .15 + .85 * (1 + math.cos(math.pi*(epoch-1)/(EPOCHS-1))) / 2
        optimizer.param_groups[0]["lr"] = .00008*decay
        optimizer.param_groups[1]["lr"] = .0006*decay
        loss_sum = 0.
        for _ in range(STEPS):
            ids = rng.choice(len(train), BATCH, replace=True, p=mass)
            batch = [np.asarray(augment(Image.fromarray(images[train[i][key]]))) for i in ids]
            x, y = browser_input(batch,"cuda"), torch.as_tensor(target[ids],device="cuda")
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            # With no negative supervision the appended browser abstention slot is excluded from training.
            loss = F.cross_entropy(logits if reject_class else logits[:, :len(CHORDS)],y,label_smoothing=.02)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach())
        val_score = evaluate(model,val,images,key,"cuda")
        history.append(dict(epoch=epoch, training_loss=loss_sum/STEPS,
                            validation_correct=val_score["correct"], validation_total=val_score["total"],
                            macro_recall=val_score["macro_recall"], nll=val_score["nll"]))
        if best is None or rank(val_score) > rank(best["validation"]):
            best = dict(epoch=epoch,validation=val_score)
            best_weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch % 2 == 0 and epoch < EPOCHS:
            save_pt(resume,dict(identity=identity,model=model.state_dict(),optimizer=optimizer.state_dict(),
                                history=history,best=best,best_weights=best_weights))
        save_json(folder/"curve.json",history)
        print(f"{name:21s} epoch {epoch:2d}: {val_score['correct']}/{val_score['total']} held validation performances",flush=True)
    save_pt(best_path,best_weights)
    saved = dict(**best, name=name, identity=identity, crop=crop, normalization=mode, history=history,
                 checkpoint_sha256=sha(best_path), seconds_this_session=round(time.monotonic()-start_time,2))
    save_json(result,saved)
    if resume.is_file():
        resume.unlink()
    return saved


class BrowserOutputs(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        logits = self.model(x)
        return logits, logits.softmax(1)


def export_browser(model, selected, validation, images, output, reject_class):
    import onnx
    import onnxruntime as ort
    model = model.cpu().eval()
    module = BrowserOutputs(model).eval()
    key = "file" if selected["crop"] == "hand" else "fretboard_file"
    usable = [i for i,r in enumerate(validation) if r.get("fretboard_file")]
    example = browser_input([images[validation[usable[0]][key]]],"cpu")
    temp = output/"five-chords.partial.onnx"
    torch.onnx.export(module, example, temp, opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["logits","probabilities"],
                      dynamic_axes={"input":{0:"batch"},"logits":{0:"batch"},"probabilities":{0:"batch"}})
    onnx.checker.check_model(str(temp))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(temp), sess_options=opts, providers=["CPUExecutionProvider"])
    probabilities = [None] * len(validation)
    max_error = 0.
    with torch.inference_mode():
        for start in range(0,len(usable),BATCH):
            ids = usable[start:start+BATCH]
            x = browser_input([images[validation[i][key]] for i in ids],"cpu")
            actual_logits, actual_prob = session.run(["logits","probabilities"],{"input":x.numpy()})
            expected_logits, expected_prob = module(x)
            np.testing.assert_allclose(actual_logits,expected_logits.numpy(),atol=.0002,rtol=.0001)
            np.testing.assert_allclose(actual_prob,expected_prob.numpy(),atol=.00005,rtol=.0001)
            max_error = max(max_error,float(np.max(np.abs(actual_prob-expected_prob.numpy()))))
            for i,p in zip(ids,actual_prob):
                probabilities[i] = p
    replay = grouped(validation, probabilities)
    def decisions(score):
        return [(v["player"],v["hold"],v["truth"],v["predicted"]) for v in score["holds"]]
    if decisions(replay) != decisions(selected["validation"]):
        raise RuntimeError("The ONNX model changed one or more Colab validation decisions.")
    digest = sha(temp)
    final = output/f"five-chords-{digest[:10]}.onnx"
    temp.replace(final)
    save_json(output/"onnx-validation.json",replay)
    meta = dict(file=final.name,onnx_sha256=digest,checkpoint_sha256=selected["checkpoint_sha256"],
                name="Five open chords / MobileNetV2",profile="five_chords",labels=LABELS,
                cutoff=CUTOFF,opset=17,input="input",input_layout="NCHW, ImageNet-normalized RGB, 224 square",
                crop=selected["crop"],normalization=selected["normalization"],outputs=["logits","probabilities"],
                explicit_other_supervision=reject_class,verification_frames=len(usable),
                validation_hold_decisions_matched=len(replay["holds"]),maximum_probability_difference=max_error)
    save_json(output/"model.json",meta)
    return meta


def run(data, output, weights=None):
    hardware = hosted_gpu()
    output.mkdir(parents=True,exist_ok=True)
    if weights is None:
        # Keep this verified initialization with the persistent experiment for a mounted-Drive restart.
        weights = output/"website-backbone.pt"
        if not weights.exists():
            with zipfile.ZipFile(data) as z:
                payload = z.read("website-backbone.pt")
            if hashlib.sha256(payload).hexdigest() != WARM_SHA:
                raise ValueError("The bundled backbone is not the registered guitar model.")
            temp = weights.with_suffix(".partial.pt")
            temp.write_bytes(payload)
            temp.replace(weights)
    if sha(weights) != WARM_SHA:
        raise ValueError("Unexpected warm-start checkpoint.")
    train, val, images, summary = load_pairs(data)
    reject_class = any(r["chord"] == "unknown" for r in train)
    identity = {"data_sha256":sha(data),"code_sha256":sha(__file__),"initial_weights_sha256":WARM_SHA,
                "seed":SEED,"epochs":EPOCHS,"steps":STEPS,"batch":BATCH,"cutoff":CUTOFF,"labels":LABELS}
    config = output/"protocol.json"
    if config.exists() and json.loads(config.read_bytes())["identity"] != identity:
        raise ValueError("This output folder already belongs to another input package or trainer.")
    if not config.exists():
        save_json(config,dict(identity=identity,hardware=hardware,input_counts=summary,
                 arms=[f"{c}-{m}" for c,m in ARMS],explicit_other_supervision=reject_class,
                 augmentation="All fits: uniform ±15° rotation, ±5% x/y translation, brightness/contrast/saturation 0.2.",
                 selection="Highest five-chord macro recall, then lowest hold-level five-chord NLL. Exact ties prefer earlier listed arm and epoch.",
                 missing_pairs="Same training rows in every arm. Any missing validation frame yields one unknown decision for that entire hold.",
                 heldout_test_loaded=False))
    print(f"Hosted {hardware['accelerator']} | {len(train)} paired training rows | {len(val)} validation frames",flush=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    results = [fit(output,f"{crop}-{mode}",identity,weights,train,val,images,mode,crop,reject_class)
               for crop,mode in ARMS]
    winner = max(results,key=lambda item:rank(item["validation"]))
    saved = dict(selected=winner["name"],checkpoint_sha256=winner["checkpoint_sha256"],epoch=winner["epoch"],
                 identity=identity,hardware=hardware,explicit_other_supervision=reject_class,
                 independent_test_used_for_selection=False,validation=winner["validation"],
                 comparison=[{"name":rec["name"],"epoch":rec["epoch"],**{k:rec["validation"][k] for k in
                             ("correct","total","macro_recall","nll","other_false_accepts","other_total")}} for rec in results])
    save_json(output/"selection.json",saved)
    selected_model = PlayerModel(winner["normalization"],reject_class)
    selected_model.load_state_dict(torch.load(output/winner["name"]/"best.pt",map_location="cpu",weights_only=True))
    export = export_browser(selected_model,winner,val,images,output,reject_class)
    print(json.dumps({"selection":winner["name"],"development":[winner["validation"]["correct"],winner["validation"]["total"]],
                      "onnx":export["file"],"parity_holds":export["validation_hold_decisions_matched"]}),flush=True)
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True,help="Prepared paired training/validation ZIP")
    parser.add_argument("--weights",type=Path,help="Optional external copy of the original guitar checkpoint")
    parser.add_argument("--output",type=Path,required=True,help="Persistent Colab/Drive experiment directory")
    args = parser.parse_args()
    run(args.data,args.output,args.weights)
