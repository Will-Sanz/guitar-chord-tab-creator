"""Compare ordinary balanced fitting with matched-camera E, Em and Am examples."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

import five_chord_study as base
from five_chord_extension import AuxiliaryModel, auxiliary_label, rank, sampling
import five_chord_extension as expanded

EPOCHS = 8
BATCH = 32
SEED = 781
SHAPES = ("E", "Em", "Am")
ARMS = {
    "named-negative-control": ("center", 1.5, 1.1, True, False),
    "matched-camera-shapes": ("center", 1.5, 1.1, True, False),
}


def matched_groups(rows):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for index, row in enumerate(rows):
        chord = row["original_chord"]
        camera = row.get("camera")
        if camera and chord in SHAPES and row.get("same_camera_match_eligible", True):
            group = row["player"], row["source"], camera
            groups[group][chord][row["hold"]].append(index)
    selected = []
    for camera, by_chord in sorted(groups.items()):
        if all(chord in by_chord for chord in SHAPES):
            selected.append((camera, {chord: list(by_chord[chord].values()) for chord in SHAPES}))
    if len(selected) < 4:
        raise ValueError("Too few independently sourced cameras for the matched-shape trial.")
    return selected


def draw_batch(rng, rows, mass, groups, match):
    reference = rng.choice(len(groups), 4, replace=False)
    cameras = [reference for _ in SHAPES] if match else [
        reference, rng.choice(len(groups), 4, replace=False), rng.choice(len(groups), 4, replace=False)
    ]
    triples = []
    for selection in zip(*cameras, strict=True):
        indices = []
        for chord, group_index in zip(SHAPES, selection, strict=True):
            holds = groups[group_index][1][chord]
            indices.append(int(rng.choice(holds[int(rng.integers(len(holds)))])))
        triples.append(indices)
    plain = rng.choice(rows, BATCH - len(triples) * len(SHAPES), replace=True, p=mass)
    return plain, triples


def rank_shape_pairs(logits, triplet_count):
    named = [expanded.AUXILIARY.index(chord) for chord in SHAPES]
    focus = logits[-triplet_count * len(named):, named].reshape(triplet_count, len(named), len(named))
    correct = focus.diagonal(dim1=1, dim2=2)
    win = correct[:, :, None] + correct[:, None, :] - focus - focus.transpose(1, 2)
    return torch.nn.functional.softplus(-win[:, [0, 0, 1], [1, 2, 2]]).mean()


def fit(arm, output, identity, source, train, development, images, groups, steps):
    folder = output / arm
    folder.mkdir(exist_ok=True)
    result, best_file = folder / "result.json", folder / "best.pt"
    if result.exists():
        saved = json.loads(result.read_bytes())
        if saved["identity"] != identity or base.sha(best_file) != saved["checkpoint_sha256"]:
            raise ValueError(f"Saved result differs for {arm}.")
        return saved

    normalization, negatives, light_pair, _, _ = ARMS[arm]
    torch.manual_seed(SEED)
    model = AuxiliaryModel(normalization, source).cuda()
    optimizer = torch.optim.AdamW([
        {"params": model.network.features.parameters()}, {"params": model.network.classifier.parameters()},
    ], weight_decay=.001)
    jitter = transforms.Compose([
        transforms.RandomAffine(15, translate=(.05, .05), interpolation=transforms.InterpolationMode.BILINEAR,
                                fill=(124, 116, 104)),
        transforms.ColorJitter(brightness=.2, contrast=.2, saturation=.2),
    ])
    mass = sampling(train, negatives, light_pair)
    fields = [Image.fromarray(images[row["fretboard_file"]]) for row in train]
    labels = np.array([auxiliary_label(row) for row in train])
    match = arm == "matched-camera-shapes"
    curve, best = [], None
    started = time.monotonic()
    for epoch in range(1, EPOCHS + 1):
        torch.manual_seed(SEED + epoch)
        rng = np.random.default_rng(SEED + epoch)
        train_from = len(model.network.features) if epoch <= 2 else 14
        model.train()
        for index, block in enumerate(model.network.features):
            trainable = index >= train_from
            block.requires_grad_(trainable).train(trainable)
        decay = .2 + .8 * (1 + math.cos(math.pi * (epoch - 1) / (EPOCHS - 1))) / 2
        optimizer.param_groups[0]["lr"] = .00006 * decay
        optimizer.param_groups[1]["lr"] = .00055 * decay
        total_loss = 0.0
        for _ in range(steps):
            plain, triples = draw_batch(rng, len(train), mass, groups, match)
            pixels = [np.asarray(jitter(fields[i])) for i in plain]
            targets = plain.tolist()
            for triplet in triples:
                seed = int(rng.integers(2**31))
                for index in triplet:
                    torch.manual_seed(seed)
                    pixels.append(np.asarray(jitter(fields[index])))
                    targets.append(index)
            x = base.browser_input(pixels, "cuda")
            y = torch.as_tensor(labels[targets], device="cuda")
            optimizer.zero_grad(set_to_none=True)
            logits = model.detailed_logits(x)
            loss = torch.nn.functional.cross_entropy(logits, y, label_smoothing=.02) + .14 * rank_shape_pairs(logits, len(triples))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.item()
        scores = base.evaluate(model, development, images, "fretboard_file", "cuda")
        curve.append(dict(epoch=epoch, training_loss=total_loss / steps, validation_correct=scores["correct"],
                          validation_total=scores["total"], macro_recall=scores["macro_recall"],
                          nll=scores["nll"], other_false_accepts=scores["other_false_accepts"],
                          other_total=scores["other_total"]))
        if best is None or rank(scores) > rank(best["validation"]):
            base.save_pt(best_file, {k: v.detach().cpu() for k, v in model.state_dict().items()})
            best = dict(epoch=epoch, validation=scores)
        base.save_json(folder / "curve.json", curve)
        print(f"{arm} epoch {epoch}: {scores['correct']}/{scores['total']} targets, "
              f"{scores['other_false_accepts']}/{scores['other_total']} false accepts", flush=True)
    saved = dict(**best, name=arm, identity=identity, crop="fretboard", normalization=normalization,
                 auxiliary=True, mirrored=False, matched_batch=match, history=curve,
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
    with zipfile.ZipFile(data) as archive:
        if not source.exists():
            source.write_bytes(archive.read("website-backbone.pt"))
    if base.sha(source) != base.WARM_SHA:
        raise ValueError("Unexpected guitar-trained MobileNetV2 checkpoint.")
    train, dev, images, counts = base.load_pairs(data)
    groups = matched_groups(train)
    steps = max(36, min(60, math.ceil(len(train) / BATCH)))
    identity = dict(data_sha256=base.sha(data), code_sha256=base.sha(__file__),
                    parent_code_sha256=base.sha(base.__file__), expansion_code_sha256=base.sha(expanded.__file__),
                    initial_weights_sha256=base.WARM_SHA, labels=base.LABELS, cutoff=base.CUTOFF,
                    epochs=EPOCHS, steps=steps, batch=BATCH, seed=SEED)
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_bytes())["identity"] != identity:
        raise ValueError("Output folder belongs to a different run.")
    group_counts = [{"player": player, "source": url, "camera": camera,
                     "holds": {chord: len(holds) for chord, holds in by_chord.items()}}
                    for (player, url, camera), by_chord in groups]
    base.save_json(protocol, dict(identity=identity, hardware=hardware, input_counts=counts, arms=ARMS,
                                 matched_groups=group_counts, heldout_test_loaded=False,
                                 contrast="Both arms draw 20 balanced examples and four E/Em/Am triplets per "
                                          "batch, with shared jitter per triplet and the same pair ranking "
                                          "loss. Only the matched arm ties each triplet to the same camera.",
                                 selection="Maximize macro recall minus 0.30 times the unsupported false "
                                           "accept rate, then recall, then rejection, then lowest NLL."))
    print(f"{hardware['accelerator']} · {len(groups)} cameras with E, Em and Am · {len(train)} fitting rows", flush=True)
    records = [fit(name, output, identity, source, train, dev, images, groups, steps) for name in ARMS]
    chosen = max(records, key=lambda item: rank(item["validation"]))
    selection = dict(identity=identity, hardware=hardware, selected=chosen["name"], epoch=chosen["epoch"],
                     explicit_other_supervision=True, validation=chosen["validation"],
                     independent_test_used_for_selection=False, checkpoint_sha256=chosen["checkpoint_sha256"],
                     comparison=[dict(name=item["name"], epoch=item["epoch"], **{
                         key: item["validation"][key] for key in ("correct", "total", "macro_recall", "nll",
                                                                   "other_false_accepts", "other_total")
                     }) for item in records])
    base.save_json(output / "selection.json", selection)
    model = AuxiliaryModel(chosen["normalization"])
    model.load_state_dict(torch.load(output / chosen["name"] / "best.pt", map_location="cpu", weights_only=True))
    return base.export_browser(model, chosen, dev, images, output, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.data, args.output)
