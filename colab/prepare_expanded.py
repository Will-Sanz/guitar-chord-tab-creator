"""Package development data for ten-chord fine-tuning. Run from the repo root."""
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supervised_model import prepare_rgb, sha256

OLD = Path("scratch/final_colab")
OUT = Path("scratch/award_train")
EVIDENCE = Path("results/award_training_2026_12_03")
LABELS = ["G", "C", "D", "A", "E", "Em", "Am", "Dm", "F", "Bm", "unknown"]
AUTHOR_SHA = "1a6e8afe45165b66316c8e8c23802025f6b775f2ea2eb4269182f7da455f0414"
BASE_SHA = "49d8476632c5544f9d6bd430b83706ce8a8effedc474a1475536106ee835d8fc"


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    EVIDENCE.mkdir(exist_ok=True, parents=True)
    archive = OUT / "fret-ten-training.zip"
    base = Path("results/eight_chord_teachers_2026_11_09/finetuned.pt")
    authors = OUT / "anand-v1.zip"
    if sha256(authors) != AUTHOR_SHA or sha256(base) != BASE_SHA:
        raise ValueError("Pinned training sources or deployed weights changed")
    existing_rows = json.loads((OLD / "rows.json").read_bytes())
    existing_images = np.load(OLD / "fields.npy", mmap_mode="r")
    originals = json.loads(Path("scratch/ta_edges_20261111/rows.json").read_bytes())
    source_labels = {r["hold_id"]: r["source_chord"] for r in originals if r.get("source_chord")}
    summary, rows, seen = {}, [], set()

    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as package:
        def add(image, label, split, pool, player, hold, source):
            pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
            if pixel_hash in seen:
                return
            seen.add(pixel_hash)
            name = f"images/{len(rows):05d}.png"
            encoded = io.BytesIO()
            Image.fromarray(image).save(encoded, format="PNG", compress_level=1)
            package.writestr(name, encoded.getvalue())
            rows.append(dict(file=name, split=split, pool=pool, player=player, hold=hold,
                             chord=label, source=source, sha256=pixel_hash))

        for row, image in zip(existing_rows, existing_images, strict=True):
            label = row["chord"]
            if label == "unknown" and source_labels.get(row["hold"]) == "Bm":
                label = "Bm"
            split = "train" if row["split"] in {"legacy", "additional"} else row["split"]
            add(image, label, split, "project", row["player"], row["hold"], row["recording"])
        with np.load("scratch/ta_edges_20261111/inputs.npz", allow_pickle=False) as original_images:
            images = original_images["images"]
            for i, row in enumerate(originals):
                if row.get("source_chord") == "Bm" and row["benchmark"] == "released":
                    add(images[i], "Bm", "validation", "project", row["instructor_id"],
                        row["hold_id"], str(row["video_number"]))

        # Two Nikon folders share a single source family. Their hand rectangles come from
        # the original annotations. Folder 0 contains web images of unresolved provenance.
        photo_root = Path("scratch/finger_fret_20261108/albert_data")
        chord_lists = defaultdict(list)
        for entry in json.loads(Path("data/finger_fret_20261108/labels.json").read_bytes()):
            values = [entry[k] for k in sorted(entry)]
            if len(values) == 2:
                chord_lists[str(values[0])].append(values[1])
        for group in ("1", "2"):
            for file in sorted((photo_root / group).glob("image*.jpg")):
                index = int(file.stem[5:]) - 1
                if index >= len(chord_lists[group]):
                    continue
                chord = chord_lists[group][index]
                if chord not in LABELS:
                    continue
                box = np.loadtxt(file.with_name(file.stem + "_hand.csv"), delimiter=",", ndmin=2)
                (x0, y0), (x1, y1) = box.astype(int)
                bgr = cv2.imread(str(file))
                if not (0 <= x0 < x1 <= bgr.shape[1] and 0 <= y0 < y1 <= bgr.shape[0]):
                    raise ValueError(f"Invalid original hand annotation {file}")
                add(prepare_rgb(bgr[y0:y1, x0:x1]), chord, "train", "annotated", "Albert Nikon",
                    f"nikon-{group}-{index+1}", f"Albert/{group}/{file.name}")

        # The publication's validation and test folders are never read. Original people
        # are not identified in its training filenames, so this pool has one source vote.
        with zipfile.ZipFile(authors) as public:
            for name in sorted(public.namelist()):
                if not re.fullmatch(r"training_data/train/(C|D|Em|F|G)/[^/]+\.(jpg|jpeg|png)", name, re.I):
                    continue
                chord = name.split("/")[2]
                contents = public.read(name)
                bgr = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError(f"Undecodable published crop {name}")
                add(prepare_rgb(bgr), chord, "train", "published", "Anand training collection",
                    re.sub(r"\.rf\.[^.]+", "", Path(name).stem), name)

        extra_manifest = OUT / "bm_public.json"
        if extra_manifest.is_file():
            for row in json.loads(extra_manifest.read_bytes()):
                file = OUT / "bm-public" / row["local"]
                if sha256(file) != row["sha256"]:
                    raise ValueError(f"Changed B minor image {file}")
                bgr = cv2.imread(str(file))
                add(prepare_rgb(bgr), "Bm", "train", "published", "dduka guitar-chords",
                    row["original"], row["remote"])

        identities = defaultdict(set)
        for row in rows:
            identities[row["player"]].add(row["split"])
        if any(len(splits) > 1 for splits in identities.values()):
            raise ValueError("A named player crosses a split")
        for split in ("train", "validation", "historical"):
            subset = [r for r in rows if r["split"] == split]
            groups = {(r["player"], r["hold"], r["chord"]) for r in subset}
            summary[split] = dict(fields=len(subset), groups=len(groups),
                                  classes=dict(Counter(x[2] for x in groups)),
                                  images_by_pool=dict(Counter(r["pool"] for r in subset)))
        if set(summary["train"]["classes"]) != set(LABELS) or set(summary["validation"]["classes"]) != set(LABELS[:-1]):
            raise ValueError("Incomplete training or validation vocabulary")
        package.writestr("rows.json", json.dumps(rows))
        package.write(base, "website-backbone.pt")
        package.writestr("labels.json", json.dumps(LABELS))
    digest = sha256(archive)
    parts = []
    with archive.open("rb") as stream:
        for i, data in enumerate(iter(lambda: stream.read(64*1024*1024), b""), 1):
            path = archive.with_name(archive.name + f".{i:03}")
            path.write_bytes(data)
            parts.append(dict(name=path.name, bytes=len(data), sha256=sha256(path)))
    manifest = dict(labels=LABELS, archive_sha256=digest, parts=parts, counts=summary,
                    initial_weights_sha256=BASE_SHA, public_training_archive_sha256=AUTHOR_SHA,
                    public_training_license="CC BY-SA 4.0, Jasraj Anand, Nikshith Menta and Sara Cortez",
                    original_photo_identities="Anonymous published training photos cannot certify performer identity.",
                    test_examples_in_package=0)
    (EVIDENCE / "inputs.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
