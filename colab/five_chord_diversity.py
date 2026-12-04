"""Compare old-camera resampling with six additional guitarists on a hosted Colab GPU."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
from PIL import Image
import torch

import five_chord_extension as expanded
import five_chord_study as base
import five_chord_views as views


STUDY = "six-additional-guitarists-v1"
DATA_SHA = "03b5e0983022daae4469d49d3ce65b4d62cc091e4f435c914474d2d83e0d7cc2"
DEV_SHA = "ddd61a4260b3d6c400873e4be40c41520438d564ef4d766828b016ca297ca6f4"
ARMS = ("resampled-legacy-control", "six-guitarist-diversity")
FOCUS = ("C", "D", "E", "Em", "G", "A", "Am", "Dm")
COMMON = 24
STEPS = 42


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def check_membership(train, dev, preparation):
    for label, part in (("training", train), ("development", dev)):
        for key in ("player", "source"):
            if sorted({r[key] for r in part}) != preparation[f"{label}_{key}s"]:
                raise ValueError(f"Unmatched registered {label} {key} roster.")
    keys = ("player", "source", "hold", "original_chord", "sha256", "fretboard_sha256")
    encoded = json.dumps([[r[k] for k in keys] for r in dev], ensure_ascii=False, separators=(",", ":")).encode()
    if sha_bytes(encoded) != DEV_SHA or preparation["development_membership_sha256"] != DEV_SHA:
        raise ValueError("The registered five-source development set differs.")
    old = [r for r in train if r["pool"] != "retired_five_video"]
    new = [r for r in train if r["pool"] == "retired_five_video"]
    if (len(old), len(new), len(dev)) != (1344, 390, 171) or old + new != train:
        raise ValueError("Expected 1344 original rows followed by 390 additional paired frames.")
    holds = {(r["player"], r["hold"]): r["chord"] for r in dev}
    if (sum(c != "unknown" for c in holds.values()), sum(c == "unknown" for c in holds.values())) != (31, 18):
        raise ValueError("The registered development holds differ.")
    return old


def video_pool(rows, offset):
    groups = {chord: defaultdict(lambda: defaultdict(list)) for chord in FOCUS}
    for i, row in enumerate(rows, offset):
        chord = row["original_chord"]
        if chord in groups and row["pool"] in ("paired_video", "retired_five_video") and views.distinct_views(row):
            # The numbered historical video_player_* entries lack an attributed individual.
            if not row["player"].startswith("video_player_"):
                groups[chord][row["player"]][row["hold"]].append(i)
    if any(not g for g in groups.values()):
        raise ValueError("A comparison chord lacks verified instructor video holds.")
    return groups


def matched_schedules(train, old):
    if views.EPOCHS != 8 or views.BATCH != COMMON + len(FOCUS):
        raise ValueError("The frozen wide-only recipe changed.")
    base_mass = expanded.sampling(old, 1.5, 1.1)
    pools = (video_pool(old, 0), video_pool(train[len(old):], len(old)))
    counts = {arm: {c: {p: len(v) for p, v in pool[c].items()} for c in FOCUS}
              for arm, pool in zip(ARMS, pools, strict=True)}
    if any(len(pools[1][c]) != 6 for c in FOCUS):
        raise ValueError("Six distinct new guitarists must cover each target and named negative.")
    schedules = {arm: np.empty((views.EPOCHS, STEPS, views.BATCH, 2), dtype="<i4") for arm in ARMS}
    for epoch in range(views.EPOCHS):
        common_rng = np.random.default_rng(views.SEED + epoch + 1)
        common = common_rng.choice(len(old), size=(STEPS, COMMON), p=base_mass)
        augmentation = common_rng.integers(0, 2**31, size=(STEPS, views.BATCH), dtype=np.int32)
        for arm_id, (arm, pool) in enumerate(zip(ARMS, pools, strict=True)):
            batch = schedules[arm][epoch]
            batch[:, :COMMON, 0] = common
            batch[:, :, 1] = augmentation
            for slot, chord in enumerate(FOCUS, COMMON):
                rng = np.random.default_rng([views.SEED, epoch, slot, arm_id])
                players = sorted(pool[chord])
                # Shuffle complete performer cycles. Each new guitarist contributes seven slots per chord per epoch.
                order = np.concatenate([rng.permutation(players) for _ in range((STEPS + len(players) - 1) // len(players))])
                for step, player in enumerate(order[:STEPS]):
                    holds = pool[chord][player]
                    hold = rng.choice(sorted(holds))
                    batch[step, slot, 0] = rng.choice(holds[hold])
    control, treatment = (schedules[a] for a in ARMS)
    if (not np.array_equal(control[:, :, :COMMON, :], treatment[:, :, :COMMON, :]) or
            not np.array_equal(control[..., 1], treatment[..., 1]) or control[..., 0].max() >= len(old) or
            treatment[:, :, COMMON:, 0].min() < len(old)):
        raise ValueError("Invalid matched control/treatment schedule.")
    return schedules, counts


def run(data, output):
    hardware = base.hosted_gpu()
    if base.sha(data) != DATA_SHA:
        raise ValueError("Use the frozen private diversity training ZIP.")
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(data) as z:
        prep = json.loads(z.read("preparation.json"))
        weights = z.read("website-backbone.pt")
    source = output / "website-backbone.pt"
    if sha_bytes(weights) != base.WARM_SHA or (source.exists() and base.sha(source) != base.WARM_SHA):
        raise ValueError("The original guitar-trained MobileNetV2 checkpoint differs.")
    train, dev, images, archive_counts = base.load_pairs(data)
    old = check_membership(train, dev, prep)
    schedules, pool_counts = matched_schedules(train, old)
    schedule_shas = {arm: sha_bytes(s.tobytes()) for arm, s in schedules.items()}
    identity = dict(data_sha256=DATA_SHA, code_sha256=base.sha(__file__), parent_code_sha256=base.sha(base.__file__),
                    expansion_code_sha256=base.sha(expanded.__file__), views_code_sha256=base.sha(views.__file__),
                    initial_weights_sha256=base.WARM_SHA, development_membership_sha256=DEV_SHA,
                    sample_schedule_sha256_by_arm=schedule_shas, seed=views.SEED, epochs=views.EPOCHS, steps=STEPS,
                    batch=views.BATCH, cutoff=base.CUTOFF, labels=base.LABELS)
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_bytes())["identity"] != identity:
        raise ValueError("This output folder already belongs to another study.")
    if not source.exists():
        partial = source.with_suffix(".partial.pt")
        partial.write_bytes(weights)
        partial.replace(source)
    if not protocol.exists():
        base.save_json(protocol, dict(diversity_study=STUDY, identity=identity, hardware=hardware, arms=list(ARMS),
                                     archive_counts=archive_counts, heldout_test_loaded=False,
                                     retired_cohorts_in_treatment=list(prep["retired_cohorts"]),
                                     development_target_holds=31, development_control_holds=18,
                                     development_players=prep["development_players"], development_sources=prep["development_sources"],
                                     focused_pool_holds_by_player=pool_counts, focused_slot_chords=list(FOCUS),
                                     shared_slots=COMMON, encoder_batch=2 * views.BATCH,
                                     contrast="Both arms reuse the centered, wide-only MobileNetV2 recipe and identical 24 baseline rows, augmentation seeds, eight chord slots and 42 updates per epoch. The eight reserved slots replace old instructors with six additional instructors. Holds and frames are sampled within source-balanced performer cycles.",
                                     selection="Wide-view, five-source development macro recall minus .30 times the unsupported false acceptance rate, then recall, fewer false accepts and lower NLL. Exact fit ties prefer the control."))
    pictures = {name: Image.fromarray(pixels) for name, pixels in images.items()}
    fits = []
    for arm, fitting in zip(ARMS, (old, train), strict=True):
        state = output / "training-state" / arm
        state.mkdir(parents=True, exist_ok=True)
        inner_identity = dict(**identity, fitting_arm=arm, sample_schedule_sha256=schedule_shas[arm])
        print(f"{arm}: {len(fitting)} fitting rows | 31 development targets and 18 controls | {hardware['accelerator']}", flush=True)
        fit = views.fit("wide-only-control", state, inner_identity, source, fitting, dev, images, pictures, schedules[arm])
        # Preserve the original reusable fit receipt while presenting standard arm/checkpoint paths for export and scoring.
        folder = output / arm
        folder.mkdir(exist_ok=True)
        checkpoint = folder / "best.pt"
        if not checkpoint.exists():
            partial = checkpoint.with_suffix(".partial.pt")
            shutil.copyfile(state / "wide-only-control/best.pt", partial)
            partial.replace(checkpoint)
        if base.sha(checkpoint) != fit["checkpoint_sha256"]:
            raise ValueError(f"Published checkpoint differs from {arm}'s fit.")
        record = dict(fit, name=arm, identity=identity, inner_recipe="wide-only-control")
        base.save_json(folder / "result.json", record)
        base.save_json(folder / "curve.json", record["history"])
        fits.append(record)
    winner = max(fits, key=lambda f: expanded.rank(f["validation"]))
    selection = dict(identity=identity, hardware=hardware, selected=winner["name"], epoch=winner["epoch"],
                     explicit_other_supervision=True, independent_test_used_for_selection=False,
                     checkpoint_sha256=winner["checkpoint_sha256"], validation=winner["validation"],
                     comparison=[dict(name=f["name"], epoch=f["epoch"], **{k: f["validation"][k] for k in views.SCORE_FIELDS})
                                 for f in fits])
    base.save_json(output / "selection.json", selection)
    model = expanded.AuxiliaryModel(winner["normalization"])
    model.load_state_dict(torch.load(output / winner["name"] / "best.pt", map_location="cpu", weights_only=True))
    return base.export_browser(model, winner, dev, images, output, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
