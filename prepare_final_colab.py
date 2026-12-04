"""Build the private Colab inputs from the team's reviewed crops. Run from the repo root."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
import onnxruntime as ort

from balanced_nine import inputs as historical_inputs
from basic_chords_rgb import BACKBONE, BACKBONE_SHA
from predict import crop_roi
from supervised_model import normalized, prepare_rgb, sha256
from ta_edge_experiment import nine_rows


OUT = Path("scratch/final_colab")
EVIDENCE = Path("results/final_colab_2026_12_03")
LEGACY = Path("scratch/ta_edges_20261111")
VIDEO = Path("scratch/nine_goal_20261111")
REVIEWS = Path("results/nine_goal_2026_11_11")
VALIDATION = {"UCjHMWH0YwQ1Fq3wvBc2ClAw", "UCXXQ3tERFmoYgybIvI-cU_g"}


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Input changed: {path}")


def table():
    rows, images, seen = [], [], {}
    def add(r, image, split, source):
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        identity = (split, r["chord"], r["instructor_id"], r["hold_id"])
        if digest in seen:
            if seen[digest] != identity:
                raise ValueError(f"Duplicate pixels with conflicting source, hold or split: {identity}")
            return
        seen[digest] = identity
        rows.append(dict(split=split, chord=r["chord"], player=r["instructor_id"],
                         hold=r["hold_id"], recording=str(source), sha256=digest,
                         seconds=r.get("seconds")))
        images.append(image)

    audit = read(Path("results/ta_edges_2026_11_11/data_audit.json"))
    verify(LEGACY / "inputs.npz", audit["inputs_sha256"])
    verify(LEGACY / "rows.json", audit["rows_sha256"])
    with np.load(LEGACY / "inputs.npz", allow_pickle=False) as z:
        fields = z["images"]
    for r, image in zip(nine_rows(read(LEGACY / "rows.json")), fields, strict=True):
        if r["benchmark"] != "train" or "unresolved" in r["instructor_id"] or r.get("view", 0) != 0:
            continue
        source = r.get("url") or r.get("source_id") or r.get("video_number") or r["instructor_id"]
        add(r, image, "legacy", source)
    del fields

    expanded = read(REVIEWS / "licensed_expanded_sources.json")
    inputs = [
        ("licensed_expanded", "licensed_expanded_input_freeze", "licensed_expanded_input_review", "images"),
        ("yb", "yb_input_freeze", "yb_input_review", "raw"),
        ("minor_F", "minor_F_freeze", "minor_F_review", "raw"),
        ("andy_F", "andy_F_freeze", "andy_F_review", None),
    ]
    for name, freeze_name, review_name, field in inputs:
        freeze, review = read(REVIEWS / (freeze_name + ".json")), read(REVIEWS / (review_name + ".json"))
        if not review.get("admitted", review.get("admitted_for_training")):
            raise ValueError(f"Unreviewed source: {name}")
        rowfile, cache = VIDEO / (name + "_rows.json"), VIDEO / (name + "_inputs.npz")
        verify(rowfile, freeze["rows_sha256"])
        verify(cache, review.get("input_sha256") or review["inputs_sha256"])
        source_rows = read(rowfile)
        if field:
            with np.load(cache, allow_pickle=False) as z:
                fields = z[field]
        else:
            # This old cache contains pose-aligned fields only. Recreate the browser's input.
            video = VIDEO / "andyF.mp4"
            verify(video, freeze["source"]["video_sha256"])
            cap = cv2.VideoCapture(str(video))
            fields = []
            try:
                for r in source_rows:
                    cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * r["seconds"])
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError("Could not reconstruct Andy's hand crop")
                    fields.append(prepare_rgb(crop_roi(frame, r["roi"])[0]))
            finally:
                cap.release()
        if len(source_rows) != len(fields):
            raise ValueError(f"Frame/metadata length mismatch for {name}")
        for i in review.get("admitted_indices", range(len(source_rows))):
            r = source_rows[i]
            if name == "licensed_expanded" and r["corpus"] == "ybF":
                continue  # Replaced by the reviewed nine-chord series.
            source = (r.get("video_id") or (freeze.get("sources") or {}).get(r.get("source"), {}).get("id")
                      or expanded[r["corpus"]]["id"])
            split = "validation" if r["instructor_id"] in VALIDATION else "additional"
            add(r, fields[i], split, source)

    old_rows, old_images = historical_inputs()
    for r, image in zip(old_rows, old_images, strict=True):
        add(r, image, "historical", r["source"])
    for key in ("player", "recording", "hold"):
        seen_splits = defaultdict(set)
        for r in rows:
            seen_splits[r[key]].add("train" if r["split"] in {"legacy", "additional"} else r["split"])
        if any(len(s) != 1 for s in seen_splits.values()):
            raise ValueError(f"{key} crosses a split")
    return rows, np.stack(images)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    rows, fields = table()
    model = read(Path("web/model.json"))
    labels = model["labels"]
    for split in ("legacy", "validation", "historical"):
        observed = {r["chord"] for r in rows if r["split"] == split}
        if observed != set(labels if split == "legacy" else labels[:-1]):
            raise ValueError(f"Incomplete vocabulary for {split}: {observed}")
    counts = {}
    for split in ("legacy", "additional", "validation", "historical"):
        members = [r for r in rows if r["split"] == split]
        holds = {(r["player"], r["hold"], r["chord"]) for r in members}
        counts[split] = dict(frames=len(members), holds=len(holds),
                             players=len({r["player"] for r in members}),
                             holds_by_chord=dict(Counter(c for _, _, c in sorted(holds))))
    if counts["validation"]["holds_by_chord"] != dict.fromkeys(labels[:-1], 2):
        raise ValueError("The two reserved validation players must each supply all nine labels")

    # Run the released browser graph as a frozen control. This performs inference only.
    model_path = Path("web") / model["file"]
    verify(model_path, model["onnx_sha256"])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    reference = {}
    eval_rows = [i for i,r in enumerate(rows) if r["split"] in {"validation","historical"}]
    for i in eval_rows:
        logits = session.run(None, {session.get_inputs()[0].name: normalized(fields[i:i+1])})[0][0]
        probs = np.exp(logits - logits.max())
        reference[str(i)] = (probs / probs.sum()).tolist()
    write(OUT / "rows.json", rows)
    write(OUT / "deployed.json", reference)
    np.save(OUT / "fields.npy", fields, allow_pickle=False)
    verify(BACKBONE, BACKBONE_SHA)
    source_files = ["licensed_expanded_sources", "yb_series_sources", "andy_F_freeze", "minor_F_freeze"]
    credit = {name: read(REVIEWS / (name + ".json")) for name in source_files}
    credit["legacy"] = ["Albert Mitjans chord-detection video annotations", "Justin Sandercoe", "Owen / Guitar Mastery Method",
                        "Rob Swift / Swiftlessons", "Dave Ruchpaul", "Hal Stead", "Tom Godfrey", "Tony Valley"]
    write(OUT / "sources.json", credit)
    manifest = dict(labels=labels, counts=counts, input_pixels_sha256=sha256(OUT / "fields.npy"),
                    rows_sha256=sha256(OUT / "rows.json"), deployed_onnx_sha256=model["onnx_sha256"],
                    reference_probabilities_sha256=sha256(OUT / "deployed.json"), weights_sha256=BACKBONE_SHA,
                    sources_sha256=sha256(OUT / "sources.json"),
                    validation_players=sorted(VALIDATION), independent_final_included=False)
    write(EVIDENCE / "input_manifest.json", manifest)
    archive = OUT / "fret-course-inputs.zip"
    temp = archive.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for name in ("fields.npy", "rows.json", "deployed.json", "sources.json"):
            z.write(OUT / name, name)
        z.write(EVIDENCE / "input_manifest.json", "manifest.json")
        z.write(BACKBONE, "imagenet.pth")
        for label in ("G","C","D","Em","Am"):
            clip = Path("data/recorded_strums/clips") / f"{label}_strum1.mp4"
            z.write(clip, "demo/" + clip.name)
    temp.replace(archive)
    # Two parts fit the Drive connector's per-file upload limit.
    part_size = (archive.stat().st_size + 1) // 2
    with archive.open("rb") as stream:
        for number in (1, 2):
            part = archive.with_name(f"{archive.name}.{number:03d}")
            part.write_bytes(stream.read(part_size))
    print(json.dumps(counts, indent=2))
    print(archive, archive.stat().st_size, sha256(archive), flush=True)


if __name__ == "__main__":
    main()
