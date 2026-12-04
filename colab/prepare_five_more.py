"""Add six guitarists from two retired tests to the private Colab fitting archive."""
import argparse
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import json

from prepare_five_diversity import add, data, digest, dev_fingerprint, identities

BASE_SHA = "03b5e0983022daae4469d49d3ce65b4d62cc091e4f435c914474d2d83e0d7cc2"
COHORTS = ("five_confirmation_shapes", "five_confirmation_views")
ROOT = Path(__file__).resolve().parents[1]


def supplement(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    batch, receipts = [], {}
    with ZipFile(output, "w") as target:
        for cohort in COHORTS:
            folder = ROOT / "results" / (cohort + "_2026_12_04")
            archive = ROOT / "scratch" / cohort / "five-chord-confirmation.zip"
            freeze = json.loads((folder / "freeze.json").read_bytes())
            if digest(archive.read_bytes()) != freeze["archive_sha256"] or freeze["exact_matches"] or freeze["strong_affine_matches"]:
                raise ValueError(f"Unverified retired cohort: {cohort}")
            for field in ("manifest", "design", "overlap"):
                if digest((folder / f"{field}.json").read_bytes()) != freeze[f"{field}_sha256"]:
                    raise ValueError(f"Unverified {cohort} {field}.")
            with ZipFile(archive) as old:
                for field in ("manifest", "rows"):
                    if digest(old.read(f"{field}.json")) != freeze[f"{field}_sha256"]:
                        raise ValueError(f"Changed {cohort} {field}.")
                manifest = json.loads(old.read("manifest.json"))
                for original in json.loads(old.read("rows.json")):
                    row = dict(original, split="train", pool="recent_guitarist_video", origin_cohort=cohort)
                    if not row["paired"]:
                        raise ValueError("Incomplete paired frames.")
                    for name, expected in (("file", "sha256"), ("fretboard_file", "fretboard_sha256")):
                        payload = old.read(row[name])
                        if digest(payload) != row[expected]:
                            raise ValueError("A registered crop changed.")
                        row[name] = f"{cohort}/{row[name]}"
                        add(target, row[name], payload)
                    batch.append(row)
                receipts[cohort] = dict(players=manifest["people"], holds=freeze["holds"],
                                        manifest_sha256=freeze["manifest_sha256"], archive_sha256=freeze["archive_sha256"])
        add(target, "new-rows.json", data(batch))
        add(target, "retired-cohorts.json", data(receipts))
    print("Supplement", len(batch), "rows", output.stat().st_size, digest(output.read_bytes()))


def merge(base, extra, output, receipt):
    if digest(base.read_bytes()) != BASE_SHA:
        raise ValueError("The registered predecessor archive differs.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(base) as prior, ZipFile(extra) as new, ZipFile(output, "w") as target:
        previous = json.loads(prior.read("rows.json"))
        previous_receipt = json.loads(prior.read("preparation.json"))
        additions = json.loads(new.read("new-rows.json"))
        retired = json.loads(new.read("retired-cohorts.json"))
        if len(additions) != 375 or len({r["player"] for r in additions}) != 6:
            raise ValueError("Expected 75 holds and 375 frames from six additional guitarists.")
        for left in (previous, [r for r in additions if r["origin_cohort"] == COHORTS[0]]):
            right = additions if left is previous else [r for r in additions if r["origin_cohort"] == COHORTS[1]]
            a, b = identities(left), identities(right)
            if any(a[key] & b[key] for key in a):
                raise ValueError("A known player, source or encoded/decoded crop overlaps.")
        fitting = [r for r in previous if r["split"] == "train"] + additions
        development = [r for r in previous if r["split"] == "validation"]
        if dev_fingerprint(development) != previous_receipt["development_membership_sha256"]:
            raise ValueError("The five-source development membership changed.")
        for archive, omitted in ((prior, {"rows.json", "preparation.json"}),
                                 (new, {"new-rows.json", "retired-cohorts.json"})):
            for name in archive.namelist():
                if name not in omitted:
                    add(target, name, archive.read(name))
        roster = {f"{p}_{k}s": sorted({r[k] for r in part}) for p, part in
                  (("training", fitting), ("development", development)) for k in ("player", "source")}
        aliases = sorted(set(previous_receipt["player_aliases"]) | set(roster["training_players"]) |
                         {name for source in retired.values() for name in source["players"].values()})
        prep = dict(**roster, player_aliases=aliases, previous_archive_sha256=BASE_SHA,
                    parent_supplement_sha256=digest(extra.read_bytes()), retired_new_cohorts=retired,
                    development_membership_sha256=dev_fingerprint(development), fitting_rows=len(fitting),
                    development_rows=len(development), added_rows=len(additions),
                    fitting_chords=dict(sorted(Counter(r["original_chord"] for r in fitting).items())))
        add(target, "rows.json", data(fitting + development))
        add(target, "preparation.json", data(prep))
    hash_sum = digest(output.read_bytes())
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_bytes(data(dict(**prep, archive_sha256=hash_sum)))
    print("Training", len(fitting), "development", len(development), "archive", hash_sum)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--supplement", type=Path, required=True)
    cli.add_argument("--base", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--receipt", type=Path)
    args = cli.parse_args()
    if args.base:
        merge(args.base, args.supplement, args.output, args.receipt)
    else:
        supplement(args.supplement)
