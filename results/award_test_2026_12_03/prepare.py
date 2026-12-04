"""Rebuild the independent test pixels without running any model.

From the repository root, supply the directory of the private, pinned teaching
videos and an output directory. The public manifest identifies each video
and camera crop. No video or extracted frame is distributed in this folder.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from predict import crop_roi
from supervised_model import prepare_rgb, sha256


def prepare(manifest_path, media, destination):
    manifest = json.loads(manifest_path.read_text())
    captures = {}
    pixels, rows = [], []
    try:
        for source in manifest["sources"]:
            path = media / source["filename"]
            if sha256(path) != source["video_sha256"]:
                raise ValueError(f"Source digest mismatch for {source['id']}")
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise ValueError(f"Video is unreadable for {source['id']}")
            captures[source["id"]] = cap
        for hold in manifest["holds"]:
            cap = captures[hold["video"]]
            roi = manifest["cameras"][hold["camera"]]
            for t in hold["frame_times"]:
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1_000)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Missing frame at {hold['video']} {t}")
                image = prepare_rgb(crop_roi(frame, roi)[0])
                pixels.append(image)
                rows.append({
                    "split": "final", "hold": hold["id"], "player": hold["player"],
                    "recording": hold["video"], "chord": hold["chord"], "seconds": t,
                    "frame_index": round(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1,
                    "decoded_seconds": round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, 6),
                    "sha256": hashlib.sha256(image.tobytes()).hexdigest()
                })
    finally:
        for cap in captures.values():
            cap.release()
    if len(rows) != 300 or len(set(r["sha256"] for r in rows)) != len(rows):
        raise ValueError("Expected 300 distinct prepared frames")
    if set(Counter(r["hold"] for r in rows).values()) != {5}:
        raise ValueError("Expected five frames for every hold")
    if len(Counter((h["chord"],h["player"]) for h in manifest["holds"])) != 30:
        raise ValueError("Expected all ten chords for each of three performers")
    if set(Counter((h["chord"], h["player"]) for h in manifest["holds"]).values()) != {2}:
        raise ValueError("Expected two distinct performances per player and chord")
    destination.mkdir(parents=True, exist_ok=True)
    np.save(destination/"fields.npy", np.stack(pixels), allow_pickle=False)
    (destination/"rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    return {
        "manifest_sha256": sha256(manifest_path),
        "fields_npy_sha256": sha256(destination/"fields.npy"),
        "rows_json_sha256": sha256(destination/"rows.json"),
        "prepared_pixels_sha256": hashlib.sha256(np.stack(pixels).tobytes()).hexdigest(),
        "frames": len(pixels), "holds": len(manifest["holds"]), "players": len(manifest["players"])
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    receipt = prepare(here / "manifest.json", args.media, args.destination)
    if (here / "freeze.json").exists():
        expected = json.loads((here/"freeze.json").read_text())
        for key in ["manifest_sha256", "fields_npy_sha256", "rows_json_sha256", "prepared_pixels_sha256"]:
            if receipt[key] != expected[key]:
                raise ValueError(f"Frozen test digest mismatch for {key}")
    print(json.dumps(receipt, indent=2))
