"""Fit one MobileNetV2 on wide crops alone or on paired tight and wide crops in hosted Colab."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision import transforms

import five_chord_extension as expanded
import five_chord_study as base


EPOCHS = 8
BATCH = 32
SEED = 781
JS_WEIGHT = .1
STUDY = "paired-tight-wide-v1"
DATA_SHA = "231a930e3156ed42d8f47dcb2eb0229516125dfa0f3f9199a3a91b57dc74f98f"
MOVE_TO_DEV = ("UC9cvVvlvr-qBssphm1EdYGQ", "UCnUY8fpcfUduR-x34hQf8Hw")
ARMS = {
    "wide-only-control": ("center", 1.5, 1.1, True, False),
    "paired-tight-wide": ("center", 1.5, 1.1, True, False),
}
SCORE_FIELDS = ("correct", "total", "macro_recall", "nll", "other_false_accepts", "other_total")


def distinct_views(row):
    return row["sha256"] != row["fretboard_sha256"]


def repartition(train, dev, archived):
    for split, part in (("training", train), ("development", dev)):
        for field in ("player", "source"):
            if sorted({row[field] for row in part}) != archived[f"{split}_{field}s"]:
                raise ValueError(f"The embedded {split} {field} roster differs from its rows.")
    moved = [dict(row, split="validation") for row in train if row["player"] in MOVE_TO_DEV]
    if {r["player"] for r in moved} != set(MOVE_TO_DEV):
        raise ValueError("Both registered additional development guitarists are required.")
    train = [r for r in train if r["player"] not in MOVE_TO_DEV]
    dev = [*dev, *moved]
    rosters = {f"{name}_{field}s": sorted({r[field] for r in part})
               for name, part in (("training", train), ("development", dev)) for field in ("player", "source")}
    for field in ("players", "sources"):
        if set(rosters["training_" + field]) & set(rosters["development_" + field]):
            raise ValueError(f"Fitting and effective development share {field}.")
    def pixels(part):
        return {r[key] for r in part for key in ("sha256", "fretboard_sha256")}
    if pixels(train) & pixels(dev):
        raise ValueError("Fitting and effective development share encoded images.")
    dev_holds = {}
    for r in dev:
        key = r["player"], r["hold"]
        if dev_holds.setdefault(key, r["chord"]) != r["chord"]:
            raise ValueError(f"Conflicting labels on {key}.")
    counts = {p: Counter({"target": 0, "control": 0}) for p in rosters["development_players"]}
    for (player, _), chord in dev_holds.items():
        counts[player]["control" if chord == "unknown" else "target"] += 1
    fields = ("split", "player", "source", "hold", "original_chord", "sha256", "fretboard_sha256")
    records = [[r[key] for key in fields] for r in (*train, *dev)]
    encoded = json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode()
    real_pairs = sum(distinct_views(row) for row in train)
    receipt = dict(**rosters, moved_to_development=list(MOVE_TO_DEV),
                   split_counts={"train": len(train), "validation": len(dev)},
                   development_holds_by_player=counts,
                   development_target_holds=sum(v["target"] for v in counts.values()),
                   development_control_holds=sum(v["control"] for v in counts.values()),
                   distinct_pair_training_rows=real_pairs, single_view_training_rows=len(train) - real_pairs,
                   membership_sha256=hashlib.sha256(encoded).hexdigest())
    if (len(counts), receipt["development_target_holds"], receipt["development_control_holds"]) != (5, 31, 18):
        raise ValueError("The five registered development groups and 31/18 hold counts have changed.")
    return train, dev, receipt


def sample_schedule(rows, steps):
    spec = ARMS["wide-only-control"]
    probabilities = expanded.sampling(rows, spec[1], spec[2])
    schedule = np.empty((EPOCHS, steps, BATCH, 2), dtype="<i4")
    for epoch in range(EPOCHS):
        rng = np.random.default_rng(SEED + epoch + 1)
        schedule[epoch, :, :, 0] = rng.choice(len(rows), size=(steps, BATCH), p=probabilities)
        schedule[epoch, :, :, 1] = rng.integers(0, 2**31, size=(steps, BATCH), dtype=np.int32)
    return schedule


def augment_batch(batch, rows, pictures, jitter, use_tight):
    wide, secondary, genuine = [], [], []
    # CPU transforms reuse the same random parameters on both crops and across both arms.
    with torch.random.fork_rng(devices=[]):
        for index, seed in batch:
            row = rows[index]
            torch.default_generator.manual_seed(int(seed))
            field = np.asarray(jitter(pictures[row["fretboard_file"]]))
            pair = distinct_views(row)
            wide.append(field)
            genuine.append(pair)
            if use_tight and pair:
                torch.default_generator.manual_seed(int(seed))
                secondary.append(np.asarray(jitter(pictures[row["file"]])))
            else:
                secondary.append(field)
    return wide + secondary, genuine


def view_loss(logits, targets, genuine):
    wide, second = logits.chunk(2)
    wide_ce = F.cross_entropy(wide, targets, reduction="none", label_smoothing=.02)
    second_ce = F.cross_entropy(second, targets, reduction="none", label_smoothing=.02)
    logp, logq = wide.log_softmax(1), second.log_softmax(1)
    mid = torch.logaddexp(logp, logq) - math.log(2)
    js = .5 * ((logp.exp() * (logp - mid)).sum(1) + (logq.exp() * (logq - mid)).sum(1))
    # A genuine pair contributes one averaged labelled example. Single-photo rows contribute once.
    return torch.where(genuine, .5 * (wide_ce + second_ce) + JS_WEIGHT * js, wide_ce).mean()


def fit(arm, output, identity, source, train, dev, images, pictures, schedule):
    folder = output / arm
    folder.mkdir(exist_ok=True)
    result, checkpoint = folder / "result.json", folder / "best.pt"
    if result.is_file():
        prior = json.loads(result.read_bytes())
        if prior["identity"] != identity or base.sha(checkpoint) != prior["checkpoint_sha256"]:
            raise ValueError(f"Unmatched saved fit for {arm}.")
        return prior

    normalization = ARMS[arm][0]
    paired = arm == "paired-tight-wide"
    torch.manual_seed(SEED)
    model = expanded.AuxiliaryModel(normalization, source).cuda()
    optimizer = torch.optim.AdamW([{"params": model.network.features.parameters()},
                                   {"params": model.network.classifier.parameters()}], weight_decay=.001)
    jitter = transforms.Compose([
        transforms.RandomAffine(15, translate=(.05, .05), interpolation=transforms.InterpolationMode.BILINEAR,
                                fill=(124, 116, 104)),
        transforms.ColorJitter(brightness=.2, contrast=.2, saturation=.2),
    ])
    labels = np.array([expanded.auxiliary_label(row) for row in train])
    history, best = [], None
    started = time.monotonic()
    for epoch, batches in enumerate(schedule, 1):
        torch.manual_seed(SEED + epoch)
        model.train()
        train_from = len(model.network.features) if epoch <= 2 else 14
        for index, block in enumerate(model.network.features):
            active = index >= train_from
            block.requires_grad_(active).train(active)
        decay = .2 + .8 * (1 + math.cos(math.pi * (epoch - 1) / (EPOCHS - 1))) / 2
        optimizer.param_groups[0]["lr"] = .00006 * decay
        optimizer.param_groups[1]["lr"] = .00055 * decay
        total_loss = 0.
        for batch in batches:
            views, genuine = augment_batch(batch, train, pictures, jitter, paired)
            inputs = base.browser_input(views, "cuda")
            target = torch.as_tensor(labels[batch[:, 0]], device="cuda")
            optimizer.zero_grad(set_to_none=True)
            loss = view_loss(model.detailed_logits(inputs), target, torch.as_tensor(genuine, device="cuda"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.item()

        scores = base.evaluate(model, dev, images, "fretboard_file", "cuda")
        history.append(dict(epoch=epoch, training_loss=total_loss / len(batches), validation_correct=scores["correct"],
                            validation_total=scores["total"], **{k: scores[k] for k in SCORE_FIELDS[2:]}))
        if best is None or expanded.rank(scores) > expanded.rank(best["validation"]):
            base.save_pt(checkpoint, {k: v.detach().cpu() for k, v in model.state_dict().items()})
            best = dict(epoch=epoch, validation=scores)
        base.save_json(folder / "curve.json", history)
        print(f"{arm} epoch {epoch}: {scores['correct']}/{scores['total']} target, "
              f"{scores['other_false_accepts']}/{scores['other_total']} false accepts", flush=True)
    record = dict(**best, name=arm, identity=identity, normalization=normalization, crop="fretboard",
                  auxiliary=True, mirrored=False, paired_view_training=paired, history=history,
                  sample_schedule_sha256=identity["sample_schedule_sha256"], checkpoint_sha256=base.sha(checkpoint),
                  seconds_this_session=round(time.monotonic() - started, 2))
    base.save_json(result, record)
    return record


def run(data, output):
    hardware = base.hosted_gpu()
    if base.sha(data) != DATA_SHA:
        raise ValueError("Use the registered matched-chord archive for this comparison.")
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    output.mkdir(parents=True, exist_ok=True)
    source = output / "website-backbone.pt"
    with zipfile.ZipFile(data) as archive:
        archived = json.loads(archive.read("preparation.json"))
        weights = archive.read("website-backbone.pt")
    if hashlib.sha256(weights).hexdigest() != base.WARM_SHA or (source.is_file() and base.sha(source) != base.WARM_SHA):
        raise ValueError("Unexpected guitar-trained MobileNetV2 checkpoint.")
    train, dev, images, prior_counts = base.load_pairs(data)
    train, dev, split = repartition(train, dev, archived)
    steps = max(36, min(60, math.ceil(len(train) / BATCH)))
    schedule = sample_schedule(train, steps)
    identity = dict(data_sha256=DATA_SHA, code_sha256=base.sha(__file__), parent_code_sha256=base.sha(base.__file__),
                    expansion_code_sha256=base.sha(expanded.__file__), initial_weights_sha256=base.WARM_SHA,
                    effective_split_sha256=split["membership_sha256"],
                    sample_schedule_sha256=hashlib.sha256(schedule.tobytes()).hexdigest(),
                    labels=base.LABELS, cutoff=base.CUTOFF, epochs=EPOCHS, steps=steps, batch=BATCH, seed=SEED)
    protocol = output / "protocol.json"
    if protocol.is_file() and json.loads(protocol.read_bytes())["identity"] != identity:
        raise ValueError("This output folder already belongs to a different experiment.")
    if not source.is_file():
        source.write_bytes(weights)
    base.save_json(protocol, dict(view_study=STUDY, identity=identity, hardware=hardware, arms=ARMS,
                                 archive_input_counts=prior_counts, effective_split=split, heldout_test_loaded=False,
                                 schedule_shape=list(schedule.shape), per_step_encoder_batch=2 * BATCH, js_weight=JS_WEIGHT,
                                 contrast="Both arms use the same sampled source/hold rows, initialization, augmentation seeds, full encoder batch size and updates. Control duplicates each wide crop. The treatment replaces the second view with the native tight crop on genuine pairs. Class loss has unit weight per sampled row. Jensen-Shannon divergence uses the same coefficient in both arms and is zero for identical predictions.",
                                 selection="Wide crops only. Maximize target chord macro recall minus 0.30 times the unsupported false-accept rate, then recall, lower false acceptance and lower NLL."))
    pictures = {name: Image.fromarray(image) for name, image in images.items()}
    print(f"{hardware['accelerator']} | {len(train)} fitting rows, {split['distinct_pair_training_rows']} paired | "
          f"{split['development_target_holds']} target and {split['development_control_holds']} control holds", flush=True)
    fits = [fit(arm, output, identity, source, train, dev, images, pictures, schedule) for arm in ARMS]
    winner = max(fits, key=lambda item: expanded.rank(item["validation"]))
    selected = dict(identity=identity, hardware=hardware, selected=winner["name"], epoch=winner["epoch"],
                    explicit_other_supervision=True, validation=winner["validation"],
                    independent_test_used_for_selection=False, checkpoint_sha256=winner["checkpoint_sha256"],
                    comparison=[dict(name=f["name"], epoch=f["epoch"], **{k: f["validation"][k] for k in SCORE_FIELDS})
                                for f in fits])
    base.save_json(output / "selection.json", selected)
    model = expanded.AuxiliaryModel(winner["normalization"])
    model.load_state_dict(torch.load(output / winner["name"] / "best.pt", map_location="cpu", weights_only=True))
    return base.export_browser(model, winner, dev, images, output, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.data, args.output)
