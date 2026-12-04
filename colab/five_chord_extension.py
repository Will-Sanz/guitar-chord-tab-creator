"""Train on more guitarists and compare targeted weighting for uncommon shapes."""
import argparse
import json
import math
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

import five_chord_study as base

EPOCHS = 14
BATCH = 32
SEED = 781
ARMS = {
    "expanded-fretboard-standard": ("standard", 1.0, 1.0, False, False),
    "expanded-fretboard-centered": ("center", 1.0, 1.0, False, False),
    "expanded-fretboard-hard-shapes": ("center", 2.0, 1.25, False, False),
    "expanded-fretboard-named-negatives": ("center", 2.0, 1.25, True, False),
    "expanded-fretboard-mirrored": ("center", 2.0, 1.25, True, True),
}
AUXILIARY = base.CHORDS + ["A", "Am", "Dm", "F", "unknown"]


def sampling(rows, other_weight, minor_pair_weight):
    mass = base.balanced_weights(rows)
    subtypes = defaultdict(list)
    for i, row in enumerate(rows):
        if row["chord"] == "unknown":
            subtype = row.get("original_chord", row.get("reference", "unknown"))
            subtypes[subtype].append(i)
        elif row["chord"] in ("E", "Em"):
            mass[i] *= minor_pair_weight
    if not subtypes:
        raise ValueError("This training study needs real unsupported chord examples.")
    for indices in subtypes.values():
        mass[indices] *= other_weight / (6 * len(subtypes) * mass[indices].sum())
    return mass / mass.sum()


def rank(score):
    # The first model gained two recognized holds but overcalled unsupported shapes.
    false_accepts = score["other_false_accepts"] / max(1, score["other_total"])
    utility = score["macro_recall"] - .30 * false_accepts
    return round(utility, 9), score["macro_recall"], -false_accepts, -score["nll"]


class AuxiliaryModel(base.PlayerModel):
    """Learn similar chord shapes separately, then merge their probabilities into Unknown."""

    def __init__(self, mode, weights=None):
        super().__init__(mode, True)
        self.network.classifier = torch.nn.Linear(self.network.last_channel, len(AUXILIARY))
        if weights is not None:
            saved = torch.load(weights, map_location="cpu", weights_only=True)
            if saved["metadata"]["labels"] != base.OLD:
                raise ValueError("Unexpected guitar checkpoint label order.")
            state = {key: value for key, value in saved["state_dict"].items() if not key.startswith("classifier.")}
            missing, extra = self.network.load_state_dict(state, strict=False)
            if set(missing) != {"classifier.weight", "classifier.bias"} or extra:
                raise ValueError("Incomplete MobileNetV2 warm start.")
            with torch.no_grad():
                for index, name in enumerate(AUXILIARY):
                    if name not in base.OLD:
                        continue
                    position = base.OLD.index(name)
                    self.network.classifier.weight[index].copy_(saved["state_dict"]["classifier.weight"][position])
                    self.network.classifier.bias[index].copy_(saved["state_dict"]["classifier.bias"][position])

    def detailed_logits(self, x):
        if self.center:
            rgb = x * self.rgb_std + self.rgb_mean
            x = rgb - rgb.mean(dim=(1, 2, 3), keepdim=True)
        return self.network(x)

    def forward(self, x):
        logits = self.detailed_logits(x)
        count = len(base.CHORDS)
        return torch.cat((logits[:, :count], logits[:, count:].logsumexp(dim=1, keepdim=True)), dim=1)


def auxiliary_label(row):
    label = row["chord"] if row["chord"] != "unknown" else row.get("original_chord", "unknown")
    return AUXILIARY.index(label) if label in AUXILIARY else AUXILIARY.index("unknown")


def fit(name, spec, output, identity, source, train, validation, images, steps):
    norm, other_weight, minor_pair_weight, auxiliary, mirrored = spec
    folder = output / name
    folder.mkdir(exist_ok=True)
    result, best_file = folder / "result.json", folder / "best.pt"
    if result.exists():
        prior = json.loads(result.read_bytes())
        if prior["identity"] != identity or base.sha(best_file) != prior["checkpoint_sha256"]:
            raise ValueError(f"Saved result does not match {name}.")
        return prior

    torch.manual_seed(SEED)
    model = (AuxiliaryModel(norm, source) if auxiliary else base.initialize(source, norm, True)).cuda()
    net = model.network
    optimizer = torch.optim.AdamW([
        {"params": net.features.parameters()}, {"params": net.classifier.parameters()},
    ], weight_decay=.001)
    transforms_for_arm = [
        transforms.RandomAffine(15, translate=(.05, .05), interpolation=transforms.InterpolationMode.BILINEAR,
                                fill=(124, 116, 104)),
        transforms.ColorJitter(brightness=.2, contrast=.2, saturation=.2),
    ]
    if mirrored:
        transforms_for_arm.append(transforms.RandomHorizontalFlip(p=.5))
    augmentation = transforms.Compose(transforms_for_arm)
    probabilities = sampling(train, other_weight, minor_pair_weight)
    key = "fretboard_file"
    fields = [Image.fromarray(images[row[key]]) for row in train]
    labels = np.array([auxiliary_label(row) if auxiliary else base.LABELS.index(row["chord"]) for row in train])
    curve, best = [], None
    started = time.monotonic()
    for epoch in range(1, EPOCHS + 1):
        torch.manual_seed(SEED + epoch)
        rng = np.random.default_rng(SEED + epoch)
        train_from = len(net.features) if epoch <= 2 else 14 if epoch <= 6 else 0
        model.train()
        for index, block in enumerate(net.features):
            active = index >= train_from
            block.requires_grad_(active).train(active)
        decay = .15 + .85 * (1 + math.cos(math.pi * (epoch - 1) / (EPOCHS - 1))) / 2
        optimizer.param_groups[0]["lr"] = .00006 * decay
        optimizer.param_groups[1]["lr"] = .00055 * decay
        total_loss = 0.
        for _ in range(steps):
            indices = rng.choice(len(train), BATCH, replace=True, p=probabilities)
            x = base.browser_input([np.asarray(augmentation(fields[i])) for i in indices], "cuda")
            y = torch.as_tensor(labels[indices], device="cuda")
            optimizer.zero_grad(set_to_none=True)
            logits = model.detailed_logits(x) if auxiliary else model(x)
            loss = torch.nn.functional.cross_entropy(logits, y, label_smoothing=.02)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.item()

        measured = base.evaluate(model, validation, images, key, "cuda")
        curve.append(dict(epoch=epoch, training_loss=total_loss / steps,
                          validation_correct=measured["correct"], validation_total=measured["total"],
                          macro_recall=measured["macro_recall"], nll=measured["nll"],
                          other_false_accepts=measured["other_false_accepts"], other_total=measured["other_total"]))
        if best is None or rank(measured) > rank(best["validation"]):
            base.save_pt(best_file, {k: v.detach().cpu() for k, v in model.state_dict().items()})
            best = dict(epoch=epoch, validation=measured)
        base.save_json(folder / "curve.json", curve)
        print(f"{name} epoch {epoch}: {measured['correct']}/{measured['total']} target holds, "
              f"{measured['other_false_accepts']}/{measured['other_total']} false accepts", flush=True)

    saved = dict(**best, name=name, identity=identity, crop="fretboard", normalization=norm,
                 auxiliary=auxiliary, mirrored=mirrored, history=curve,
                 checkpoint_sha256=base.sha(best_file), seconds_this_session=round(time.monotonic() - started, 2))
    base.save_json(result, saved)
    return saved


def run(data, output):
    hardware = base.hosted_gpu()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    output.mkdir(parents=True, exist_ok=True)
    source = output / "website-backbone.pt"
    with zipfile.ZipFile(data) as inputs:
        if not source.exists():
            source.write_bytes(inputs.read("website-backbone.pt"))
    if base.sha(source) != base.WARM_SHA:
        raise ValueError("The initialization weights do not match the guitar-trained MobileNetV2.")
    train, validation, images, counts = base.load_pairs(data)
    if not any(row["chord"] == "unknown" for row in validation):
        raise ValueError("Development requires separately labeled unsupported holds.")
    steps = max(40, min(72, math.ceil(len(train) / BATCH)))
    identity = dict(data_sha256=base.sha(data), code_sha256=base.sha(__file__),
                    parent_code_sha256=base.sha(base.__file__), initial_weights_sha256=base.WARM_SHA,
                    labels=base.LABELS, cutoff=base.CUTOFF, epochs=EPOCHS, steps=steps, batch=BATCH, seed=SEED)
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_bytes())["identity"] != identity:
        raise ValueError("Output folder belongs to a different run.")
    base.save_json(protocol, dict(identity=identity, hardware=hardware, input_counts=counts, arms=ARMS,
                                 selection="Maximize macro recall minus 0.30 times the unsupported false-accept "
                                           "rate, then prefer higher recall, fewer false accepts and lower NLL.",
                                 heldout_test_loaded=False))
    print(f"{hardware['accelerator']} · {len(train)} training rows · {len(validation)} development frames", flush=True)
    fits = [fit(name, spec, output, identity, source, train, validation, images, steps)
            for name, spec in ARMS.items()]
    winner = max(fits, key=lambda arm: rank(arm["validation"]))
    selection = dict(identity=identity, hardware=hardware, selected=winner["name"],
                     epoch=winner["epoch"], validation=winner["validation"],
                     checkpoint_sha256=winner["checkpoint_sha256"], independent_test_used_for_selection=False,
                     explicit_other_supervision=True,
                     comparison=[dict(name=a["name"], epoch=a["epoch"], **{
                         key: a["validation"][key] for key in ("correct", "total", "macro_recall", "nll",
                                                                "other_false_accepts", "other_total")
                     }) for a in fits])
    base.save_json(output / "selection.json", selection)
    chosen = (AuxiliaryModel(winner["normalization"]) if winner["auxiliary"]
              else base.PlayerModel(winner["normalization"], True))
    fitted = output / winner["name"] / "best.pt"
    chosen.load_state_dict(torch.load(fitted, map_location="cpu", weights_only=True))
    meta = base.export_browser(chosen, winner, validation, images, output, True)
    print("Selected", winner["name"], "at epoch", winner["epoch"], flush=True)
    print("ONNX", meta["file"], meta["onnx_sha256"], flush=True)


if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--data", required=True, type=Path)
    command.add_argument("--output", required=True, type=Path)
    args = command.parse_args()
    run(args.data, args.output)
