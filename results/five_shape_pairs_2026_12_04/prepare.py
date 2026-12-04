"""Rebuild the private KU photo supplement and source-matched hold inventory from the project root.

Use a Python with pypdf, Pillow and numpy for 'photos'. The 'matches' command uses only the standard library.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "scratch/shape_pairs"
RECEIPT = Path(__file__).resolve().parent
BOOK = OUT / "matney-niemuth-handbook.pdf"
ARCHIVE = OUT / "ku-handbook-training.zip"
OLD = ROOT / "scratch/five_expanded/five-chord-expanded.zip"
OLD_SHA = "9a5218b352616407a50bd67f08835fe65b22abb5ef2d6499beab66c74fa74a31"
PDF_SHA = "61b3d86cec4158075ba6141cbf1fa1b86b75ca2de471bc230a1757c4573acbac"
SOURCE = "https://kuscholarworks.ku.edu/items/464b1ef9-519a-435c-b728-46b3c5fa563b"
BITSTREAM = "https://kuscholarworks.ku.edu/server/api/core/bitstreams/3de2afa0-42b6-47c8-a251-a4dbd13c53fc/content"
PLAYER = "Matney-Niemuth KU photo series"
LABELS = ["C", "D", "E", "Em", "G"]
TRIAD = ["E", "Em", "Am"]

# One finger shape per pair of angles. Printed book page = 1-indexed PDF page minus seven.
# Only unlabelled native JPEG photographic objects from the striped-shirt series.
PLATES = {
    9: ("E", [("Im2", "Im3"), ("Im5", "Im6")]),
    10: ("A", [("Im2", "Im3"), ("Im5", "Im6")]),
    11: ("G", [("Im2", "Im3"), ("Im5", "Im6")]),
    12: ("D", [("Im2", "Im3")]),
    13: ("C", [("Im2", "Im3")]),
    14: ("F", [("Im2", "Im3")]),
    17: ("Em", [("Im2", "Im3"), ("Im5", "Im6")]),
    18: ("Am", [("Im2", "Im3"), ("Im5", "Im6")]),
    19: ("Dm", [("Im2", "Im3")]),
    20: ("Bm", [("Im2", "Im3")]),
}
CROPS = {
    "front": ((.22, .10, .90, .96), (.012, .028, .94, .98)),
    "oblique": ((.15, .075, .77, .94), (.012, .018, .82, .975)),
}
# Source matching is stricter than the original training pool. An extra on-screen inset at Andy's
# first E makes that view different from his later E, Em and Am. The teacher and chord are valid.
OMIT = [("R_qmvyUDvEc", "reformed-R_qmvyUDvEc-E-35")]
GROUPS = {
    "rob_swift": ("Rob Swift", "one_recording", "One recording and fixed close camera. Separate chord changes precede the second grips."),
    "owen_gmm": ("Owen, Guitar Mastery Method", "one_recording", "All three positions come from one fixed close-up in one recording."),
    "UC9cvVvlvr-qBssphm1EdYGQ": ("Andy Guitar", "one_recording", "One teaching video and close-up; the extra E at 35 s additionally shows an instructor inset and is omitted from matched sampling."),
    "UCnUY8fpcfUduR-x34hQf8Hw": ("Jacob Lamb", "one_recording", "One fixed close-up inset. E at 145 s, Em at 159 s and E at 163 s show distinct re-formations."),
    "justin_sandercoe": ("Justin Sandercoe", "separate_lessons", "The shirt, guitar, background and framing appear similar in three different single-chord recordings. A shared recording session cannot be established."),
    "Alexander Mikhalenko Commons": ("Alexander Mikhalenko, credited photographic series", "photo_series", "One guitar and similar framing/background. Author credit and the depicted person's identity are separate. One shot per chord."),
    "Keck training collection": ("Keck photographic archive", "unidentified_photo_collection", "The blue-tinted subset looks similar. Subject identity and separate re-formations were not released."),
    "dduka guitar-chords": ("dduka photographic archive", "unidentified_photo_collection", "Aggregate with mixed camera angles and people. The available labels establish no performer-matched triple."),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(data):
    return (json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode()


def add(z, name, data):
    info = zipfile.ZipInfo(name, date_time=(2026, 12, 4, 0, 0, 0))
    info.external_attr = 0o600 << 16
    z.writestr(info, data)


def write_matches():
    if digest(OLD.read_bytes()) != OLD_SHA:
        raise ValueError("Expanded training bundle has changed.")
    with zipfile.ZipFile(OLD) as z:
        rows = json.loads(z.read("rows.json"))
    by_player = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(rows):
        label = row.get("original_chord", row["chord"])
        if row["split"] == "train" and label in TRIAD:
            by_player[row["player"]][label].append((index, row))
    complete = {p for p, fields in by_player.items() if len(fields) == len(TRIAD)}
    if complete != set(GROUPS):
        raise ValueError(f"Unexpected performer/collection coverage: {complete ^ set(GROUPS)}")
    groups = []
    for player, (credit, kind, note) in GROUPS.items():
        holds = []
        for label in TRIAD:
            grouped = defaultdict(list)
            for index, row in by_player[player][label]:
                grouped[row["hold"]].append((index, row))
            for hold, fields in sorted(grouped.items()):
                index, sample = fields[len(fields) // 2]
                seconds = [r["seconds"] for _, r in fields if "seconds" in r]
                source = sample["source"]
                entry = dict(label=label, hold=hold, source=source,
                             camera=sample.get("camera"), row_indices_zero_based=[n for n, _ in fields],
                             representative_index=index, representative_file=sample["fretboard_file"],
                             eligible_for_within_recording_sampler=kind == "one_recording" and (source, hold) not in OMIT)
                if seconds:
                    entry.update(seconds=seconds, representative_seconds=sample["seconds"])
                holds.append(entry)
        all_counts = dict(Counter(r["label"] for r in holds))
        clean_counts = Counter(r["label"] for r in holds if r["eligible_for_within_recording_sampler"])
        groups.append(dict(player=player, credit=credit, evidence=kind, review=note,
                           counts=dict(all_counts), eligible_counts=dict(clean_counts),
                           disjoint_within_recording_triples=min((clean_counts[c] for c in TRIAD), default=0), holds=holds))
    receipt = dict(base_archive=OLD.name, archive_sha256=OLD_SHA, label_order=TRIAD, groups=groups,
                   omit_from_same_camera_sampling=[dict(source=s, hold=h) for s, h in OMIT],
                   source_mapping={"rob_swift": "https://www.youtube.com/watch?v=lmWfHQpDKo0"},
                   counting="One annotated hold counts once regardless of frame count. Use the within-recording sampler only for the four reviewed video groups; other entries document source coverage. Indices address rows.json inside the pinned archive.",
                   disjoint_within_recording_triples=sum(g["disjoint_within_recording_triples"] for g in groups))
    (RECEIPT / "matched_holds.json").write_bytes(json_bytes(receipt))


def make_photos():
    from PIL import Image, ImageDraw
    import numpy as np
    from pypdf import PdfReader
    from supervised_model import prepare_rgb

    if digest(BOOK.read_bytes()) != PDF_SHA:
        raise ValueError("Wrong KU edition; obtain the original bitstream in this recipe.")
    reader = PdfReader(BOOK)
    credit = {
        "title": "Guitar Chord Handbook: An Introduction to Commonly Used Chords for Music Therapy and Music Education Students",
        "authors": ["Bill Matney", "Brenna Niemuth"], "publisher": "University of Kansas Libraries",
        "year": 2019, "copyright": "© 2019 Bill Matney", "license": "CC BY-NC 4.0",
        "license_url": "https://creativecommons.org/licenses/by-nc/4.0/",
        "item_url": SOURCE, "source_pdf_url": BITSTREAM, "source_pdf_sha256": PDF_SHA,
        "scope": "Private noncommercial course research. The copyright page excludes identified third-party material. The selected photographic plates have no third-party credit. Report the credited publication as one source; photographed identities are unconfirmed.",
        "changes": "Extracted native photographs only, cropped hand and fretboard separately, kept aspect ratio, centered with RGB padding, encoded JPEG.",
    }
    rows, review = [], []
    with zipfile.ZipFile(ARCHIVE, "w") as z:
        for page, (label, variants) in PLATES.items():
            objects = reader.pages[page - 1]["/Resources"]["/XObject"].get_object()
            for variant, views in enumerate(variants, start=1):
                hold = f"ku-{label}-fingering-{variant}"
                for orientation, name in zip(("front", "oblique"), views, strict=True):
                    ref = objects.raw_get("/" + name)
                    obj = ref.get_object()
                    if str(obj.get("/Filter")) != "/DCTDecode" or obj.get("/SMask"):
                        raise ValueError((page, name, "expected a native photographic object"))
                    photo = np.asarray(Image.open(io.BytesIO(obj.get_data())).convert("RGB"))
                    Image.fromarray(photo).save(OUT / f"{page}-{name}.png")
                    height, width = photo.shape[:2]
                    source = f"{SOURCE}#pdf-page-{page}-object-{name}"
                    row = dict(player=PLAYER, hold=hold, chord=label if label in LABELS else "other",
                               original_chord=label, split="train", source=source,
                               source_sha256=digest(obj.get_data()), pool="ku_handbook", paired=True,
                               camera="ku-" + orientation, has_paired_views=True, view_kind="paired_source",
                               source_pdf_page=page, printed_page=page-7, source_pdf_object=ref.idnum,
                               original_photo_size=[width, height], published_fingering=variant)
                    fields = []
                    for view, roi in zip(("hand", "fretboard"), CROPS[orientation], strict=True):
                        x0, y0, x1, y1 = (int(a * b) for a, b in zip(roi, (width, height, width, height)))
                        crop = prepare_rgb(photo[y0:y1, x0:x1, ::-1])
                        image = Image.fromarray(crop)
                        buf = io.BytesIO()
                        image.save(buf, format="JPEG", quality=95, subsampling=0)
                        payload = buf.getvalue()
                        filename = f"ku-handbook/{hold}-{orientation}-{view}.jpg"
                        add(z, filename, payload)
                        prefix = "" if view == "hand" else "fretboard_"
                        row[prefix + "file"] = filename
                        row[prefix + "sha256"] = digest(payload)
                        row[prefix + "rgb_sha256"] = digest(Image.open(io.BytesIO(payload)).convert("RGB").tobytes())
                        row[view + "_roi"] = roi
                        fields.append(image.resize((104, 104)))
                    review.append((label, variant, orientation, fields))
                    rows.append(row)
        prep = dict(credit=credit, row_count=len(rows), source_groups=1,
                    weighting="The two published views of a fingering share a hold ID and have one vote together. Independent performance sessions cannot be inferred from these still photographs.",
                    exclusions=["Red-shirt Em variant on PDF 17, a setup present only on Em.", "All diagrams, text, logos outside the crops, and repertoire outside the reviewed chord pages."])
        add(z, "rows.json", json_bytes(rows))
        add(z, "labels.json", json_bytes(LABELS))
        add(z, "preparation.json", json_bytes(prep))
    sheet = Image.new("RGB", (4 * 216, ((len(review) + 3) // 4) * 125), "#eeeeee")
    draw = ImageDraw.Draw(sheet)
    for i, (label, variant, orientation, fields) in enumerate(review):
        x, y = i % 4 * 216, i // 4 * 125
        for n, image in enumerate(fields):
            sheet.paste(image, (x + n * 105, y))
        draw.text((x + 3, y + 107), f"{label} / {variant} / {orientation}", fill="black")
    sheet.save(OUT / "final-crop-review.jpg", quality=94)
    receipt = dict(**prep, archive=ARCHIVE.name, archive_sha256=digest(ARCHIVE.read_bytes()), archive_bytes=ARCHIVE.stat().st_size,
                   photo_rows_by_original_label=dict(Counter(row["original_chord"] for row in rows)),
                   source_fingerings_by_original_label={lab:len({r["hold"] for r in rows if r["original_chord"] == lab}) for _, (lab, _) in PLATES.items()},
                   training_players=[PLAYER], training_sources=sorted({r["source"] for r in rows}),
                   development_players=[], development_sources=[], player_aliases=[PLAYER, "Bill Matney", "William Matney", "Brenna Niemuth"],
                   cohort_exclusions=["All prior validation and confirmation sets", "Carl Brown", "Neil Allison / Guitar Mojo", "Pascal / Instinct Guitare", "James Testani", "Kevin Vigil (no confirmed reuse grant)"],
                   rows=rows)
    (RECEIPT / "supplement.json").write_bytes(json_bytes(receipt))
    print(len(rows), len({r["hold"] for r in rows}), receipt["archive_sha256"], receipt["archive_bytes"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["photos", "matches"])
    if cli.parse_args().stage == "matches":
        write_matches()
    else:
        make_photos()
