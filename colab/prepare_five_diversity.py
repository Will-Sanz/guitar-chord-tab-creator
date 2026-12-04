"""Repackage two explicitly retired five-chord cohorts for private, training-only use."""

import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "scratch/shape_pairs/five-chord-matched-inputs.zip"
BASE_SHA = "231a930e3156ed42d8f47dcb2eb0229516125dfa0f3f9199a3a91b57dc74f98f"
RETIRED = {
    "five_confirmation": "2cef00c0fa48b2e5d9353707459319dd075de356efbf991dc8e725f40c5fcb23",
    "five_confirmation_more": "7a2da393da85fd60084957fd60b9a7bb7c7d7b34fd79a205a9f2327c60a29d93",
}
MOVED = {"UC9cvVvlvr-qBssphm1EdYGQ", "UCnUY8fpcfUduR-x34hQf8Hw"}
RESERVED = {"UCcRe9oGSu-Sjbj0lIBgOp8g", "UCvnfBBzEizi1T5unOXNCxdQ", "UCm7aLHKeFtueIENAI5Mpf7A",
            "UClASL9T1ic4d6LGhOzZDmDA", "UCfek7NpODd0S9lJPRoNksVA", "UCBLqD1AejMXEEaew2-vltRw"}
TARGETS = ("C", "D", "E", "Em", "G")
CONTROLS = ("A", "Am", "Dm")
OUTPUT = ROOT / "scratch/five_diversity/five-chord-diversity-inputs.zip"
RECEIPT = ROOT / "results/five_diversity_2026_12_04/inputs.json"


def digest(content):
    return hashlib.sha256(content).hexdigest()


def data(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def add(archive, name, content):
    info = ZipInfo(name, date_time=(2026, 12, 4, 0, 0, 0))
    info.compress_type = ZIP_STORED
    info.external_attr = 0o600 << 16
    archive.writestr(info, content)


def source_id(value):
    parsed = urlparse(value)
    return parse_qs(parsed.query).get("v", [value])[0]


def identities(rows):
    return {"players": {r["player"] for r in rows}, "sources": {source_id(r["source"]) for r in rows},
            "encoded_images": {r[k] for r in rows for k in ("sha256", "fretboard_sha256")},
            "decoded_images": {r[k] for r in rows for k in ("rgb_sha256", "fretboard_rgb_sha256")}}


def dev_fingerprint(rows):
    keys = ("player", "source", "hold", "original_chord", "sha256", "fretboard_sha256")
    return digest(json.dumps([[r[k] for k in keys] for r in rows], ensure_ascii=False, separators=(",", ":")).encode())


def read_cohort(tag, expected, archive):
    asset = ROOT / f"scratch/{tag}/five-chord-confirmation.zip"
    registry = ROOT / f"results/{tag}_2026_12_04"
    freeze = json.loads((registry / "freeze.json").read_bytes())
    if digest(asset.read_bytes()) != expected or freeze["archive_sha256"] != expected:
        raise ValueError(f"Wrong private archive for {tag}.")
    with ZipFile(asset) as z:
        if z.testzip() or len(z.namelist()) != len(set(z.namelist())):
            raise ValueError(f"Invalid private archive for {tag}.")
        for filename in ("design", "manifest", "overlap"):
            if digest((registry / (filename + ".json")).read_bytes()) != freeze[filename + "_sha256"]:
                raise ValueError(f"Unmatched {tag} {filename} receipt.")
        for filename in ("rows", "manifest"):
            if digest(z.read(filename + ".json")) != freeze[filename + "_sha256"]:
                raise ValueError(f"Unmatched embedded {filename} for {tag}.")
        manifest = json.loads(z.read("manifest.json"))
        sources = {s["id"]: s for s in manifest["sources"]}
        holds = {h["hold"]: h for h in manifest["holds"]}
        observed = defaultdict(list)
        rows = []
        for original in json.loads(z.read("rows.json")):
            h = holds[original["hold"]]
            if (original["split"] != "test" or not original["paired"] or
                    any(original[k] != h[k] for k in ("player", "source", "chord", "original_chord", "camera", "primary", "repetition"))):
                raise ValueError(f"Unregistered hold in {tag}.")
            observed[h["hold"]].append(original["seconds"])
            camera, source = manifest["cameras"][h["camera"]], sources[h["source"]]
            if source["player"] != original["player"]:
                raise ValueError(f"Unexpected recording identity in {tag}.")
            row = dict(original, split="train", pool="retired_five_video", origin_cohort=tag,
                       view_kind="paired_video", has_paired_views=True, source_video_sha256=source["sha256"],
                       hand_roi=camera["hand"], fretboard_roi=camera["fretboard"])
            for key, encoded_key, rgb_key in (("file", "sha256", "rgb_sha256"),
                                               ("fretboard_file", "fretboard_sha256", "fretboard_rgb_sha256")):
                payload = z.read(row[key])
                with Image.open(io.BytesIO(payload)) as im:
                    if (im.size != (224, 224) or digest(payload) != row[encoded_key] or
                            digest(im.convert("RGB").tobytes()) != row[rgb_key]):
                        raise ValueError(f"Changed source image in {tag}: {row[key]}")
                row[key] = f"{tag}/{row[key]}"
                add(archive, row[key], payload)
            if row["sha256"] == row["fretboard_sha256"]:
                raise ValueError(f"Missing independent tight/wide crop definition in {tag}.")
            rows.append(row)
        if (len(holds), len(observed), len(rows), len(manifest["people"])) != (39, 39, 195, 3):
            raise ValueError(f"Changed number of performers, holds or frames in {tag}.")
        for hold_id, h in holds.items():
            if (sorted(observed[hold_id]) != sorted(h["frame_times"]) or len(observed[hold_id]) != 5 or
                    h["chord"] != (h["original_chord"] if h["original_chord"] in TARGETS else "other")):
                raise ValueError(f"Changed hold schedule or class: {hold_id}")
        expected_counts = Counter({c: 2 for c in TARGETS}) + Counter(CONTROLS)
        for player in manifest["people"]:
            if Counter(h["original_chord"] for h in holds.values() if h["player"] == player) != expected_counts:
                raise ValueError(f"Changed retired class balance for {player}.")
        if freeze["exact_matches"] or freeze["strong_affine_matches"]:
            raise ValueError(f"Historical overlap review for {tag} contains a match.")
        details = dict(archive_sha256=expected, manifest_sha256=freeze["manifest_sha256"],
                       overlap_sha256=freeze["overlap_sha256"], previous_overlap_exact=0, previous_overlap_strong_affine=0,
                       players=manifest["people"], sources=manifest["sources"],
                       holds=39, targets=30, controls=9, paired_frames=195,
                       former_role="Exposed historical confirmation, now retired and restricted to fitting.")
    return rows, details


def prepare():
    if digest(BASE.read_bytes()) != BASE_SHA:
        raise ValueError("The registered matched training parent differs.")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".partial.zip")
    with ZipFile(BASE) as z, ZipFile(tmp, "w") as out:
        baseline = json.loads(z.read("rows.json"))
        base_review = json.loads(z.read("preparation.json"))
        train = [r for r in baseline if r["split"] == "train" and r["player"] not in MOVED]
        dev = [r for r in baseline if r["split"] == "validation"]
        dev.extend(dict(r, split="validation") for r in baseline if r["split"] == "train" and r["player"] in MOVED)
        if (len(train), len(dev)) != (1344, 171):
            raise ValueError("The prior 1344/171 effective split differs.")
        for name in z.namelist():
            if name not in ("rows.json", "preparation.json"):
                add(out, name, z.read(name))
        known = identities(baseline)
        additions, groups = [], {}
        for tag, expected in RETIRED.items():
            rows, groups[tag] = read_cohort(tag, expected, out)
            ids = identities(rows)
            for key, values in ids.items():
                if known[key] & values:
                    raise ValueError(f"A {key} overlap entered the retired cohort {tag}.")
                known[key].update(values)
            additions.extend(rows)
        if known["players"] & RESERVED:
            raise ValueError("A third/fourth confirmation identity entered the data.")
        fitting = train + additions
        fit_ids, dev_ids = identities(fitting), identities(dev)
        if any(fit_ids[k] & dev_ids[k] for k in fit_ids):
            raise ValueError("A fitting identifier or image overlaps development.")
        holds = {(r["player"], r["hold"], r["chord"]) for r in dev}
        targets = sum(chord in TARGETS for _, _, chord in holds)
        if (len(dev_ids["players"]), targets, len(holds) - targets) != (5, 31, 18):
            raise ValueError("Five-source development membership differs.")
        rosters = {f"{part}_{key}s": sorted({r[key] for r in rows}) for part, rows in
                   (("training", fitting), ("development", dev)) for key in ("player", "source")}
        aliases = set(rosters["training_players"] + rosters["development_players"])
        aliases.update(json.loads((ROOT / "results/five_expanded_2026_12_04/inputs.json").read_bytes()).get("player_aliases", []))
        for group in groups.values():
            aliases.update(group["players"].values())
        review = dict(**rosters, player_aliases=sorted(aliases), parent_archive_sha256=BASE_SHA,
                      private_use="Course research training only. Third-party lesson pixels remain private. Original providers retain rights.",
                      retired_cohorts=groups, parent_preparation=base_review,
                      development_membership_sha256=dev_fingerprint(dev), development_target_holds=31,
                      development_control_holds=18, development_moved_players=sorted(MOVED),
                      unchanged_development_from="paired-tight-wide-v1", reserved_third_and_fourth_players=sorted(RESERVED),
                      cross_dataset_overlap={k: 0 for k in known}, split_counts={"train": len(fitting), "validation": len(dev)},
                      training_rows_by_original_chord=dict(sorted(Counter(r["original_chord"] for r in fitting).items())),
                      historical_training_rows=len(train), additional_training_rows=len(additions),
                      additional_training_holds=78, additional_recordings=sum(len(v["sources"]) for v in groups.values()),
                      additional_rows_by_chord=dict(sorted(Counter(r["original_chord"] for r in additions).items())),
                      interpretation="Both former confirmation cohorts contain fitting evidence for this iteration, including reused test labels. Generalization needs fresh players. The inherited five-source development set is used for model selection.")
        add(out, "rows.json", data(fitting + dev))
        add(out, "preparation.json", data(review))
    with ZipFile(tmp) as z:
        if z.testzip() or len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("The resulting ZIP failed validation.")
    archive_sha = digest(tmp.read_bytes())
    if OUTPUT.exists() and digest(OUTPUT.read_bytes()) != archive_sha:
        raise ValueError("An existing final ZIP differs.")
    tmp.replace(OUTPUT)
    result = dict(**review, archive=str(OUTPUT.relative_to(ROOT)), archive_sha256=archive_sha, bytes=OUTPUT.stat().st_size)
    receipt = data(result)
    if RECEIPT.exists() and RECEIPT.read_bytes() != receipt:
        raise ValueError("An existing receipt differs.")
    RECEIPT.write_bytes(receipt)
    print(json.dumps({k: result[k] for k in ("archive", "archive_sha256", "bytes", "split_counts", "development_membership_sha256")}))


if __name__ == "__main__":
    prepare()
