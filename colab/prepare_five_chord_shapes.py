"""Merge a reviewed, training-only chord plate supplement into the paired archive."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def attach(base, base_receipt, addition, supplement, output, receipt, excluded):
    previous = json.loads(base_receipt.read_bytes())
    documented = json.loads(supplement.read_bytes())
    if file_hash(base) != previous["archive_sha256"] or file_hash(addition) != documented["archive_sha256"]:
        raise ValueError("Training inputs changed after review.")
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".partial")
    with ZipFile(base) as main, ZipFile(addition) as more, ZipFile(tmp, "w") as merged:
        rows = json.loads(main.read("rows.json"))
        additions = json.loads(more.read("rows.json"))
        if not additions or any(row["split"] != "train" for row in additions):
            raise ValueError("New plates must be labeled and training-only.")
        existing = set(main.namelist())
        training_hashes = {row[field] for row in rows for field in ("sha256", "fretboard_sha256")}
        for row in rows:
            if (row["source"], row["hold"]) in excluded:
                row["same_camera_match_eligible"] = False
        for member in sorted(existing - {"rows.json", "preparation.json"}):
            merged.writestr(member, main.read(member))
        verified_members = set()
        for row in additions:
            for key, digest in (("file", "sha256"), ("fretboard_file", "fretboard_sha256")):
                member = row[key]
                parts = Path(member)
                if parts.is_absolute() or ".." in parts.parts or member in existing:
                    raise ValueError(f"A supplement crop has a conflicting path: {member}")
                payload = more.read(member)
                if (hashlib.sha256(payload).hexdigest() != row[digest] or row[digest] in training_hashes):
                    raise ValueError(f"A supplement crop failed hash or overlap verification: {member}")
                if member not in verified_members:
                    merged.writestr(member, payload)
                    verified_members.add(member)
        rows.extend(additions)
        rosters = {
            f"{label}_{field}s": sorted({row[field] for row in rows if row["split"] == split})
            for label, split in (("training", "train"), ("development", "validation"))
            for field in ("player", "source")
        }
        if (set(rosters["training_players"]) & set(rosters["development_players"]) or
                set(rosters["training_sources"]) & set(rosters["development_sources"])):
            raise ValueError("A plate entered the development source roster.")
        prepared = dict(**rosters, split_counts=dict(Counter(row["split"] for row in rows)),
                        ids_reviewed_before_scoring=True, parent_archive_sha256=previous["archive_sha256"],
                        supplement_archive_sha256=documented["archive_sha256"],
                        source_review=Path(supplement).name, added_training_rows=len(additions),
                        excluded_from_matched_sampling=[list(item) for item in sorted(excluded)])
        merged.writestr("rows.json", json.dumps(rows, ensure_ascii=False, sort_keys=True).encode())
        merged.writestr("preparation.json", json.dumps(prepared, ensure_ascii=False, sort_keys=True).encode())
    with ZipFile(tmp) as archive:
        if archive.testzip() is not None:
            raise ValueError("The matched-chord archive failed its integrity check.")
    tmp.replace(output)
    prepared.update(archive=output.name, archive_sha256=file_hash(output), bytes=output.stat().st_size)
    receipt.write_text(json.dumps(prepared, ensure_ascii=False, indent=2) + "\n")
    return prepared


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "base-receipt", "addition", "supplement", "output", "receipt"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--exclude-matches", type=Path)
    args = parser.parse_args()
    excludes = set(map(tuple,json.loads(args.exclude_matches.read_bytes()))) if args.exclude_matches else set()
    combined = attach(args.base, args.base_receipt, args.addition, args.supplement, args.output, args.receipt, excludes)
    print(combined["split_counts"], combined["archive_sha256"], combined["bytes"], flush=True)
