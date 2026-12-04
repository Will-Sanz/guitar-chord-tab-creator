"""Rebuild the privately retained confirmation pixels. Run from the repo environment."""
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

HERE = Path(__file__).resolve().parent


def prepare(media, destination):
    manifest_path = HERE / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if sha256(HERE / "protocol.md") != manifest["protocol_sha256"]:
        raise ValueError("The preregistered protocol changed")
    expected = {(p, c) for p in manifest["players"] for c in manifest["ten_chords"]}
    actual = Counter((h["player"], h["chord"]) for h in manifest["holds"])
    if len(expected) != 30 or set(actual) != expected or set(actual.values()) != {1}:
        raise ValueError("Expected one hold for each of three players and ten chords")
    pixels, rows = [], []
    sources = {s["id"]: s for s in manifest["sources"]}
    caps = {}
    try:
        for source in sources.values():
            path = media / source["filename"]
            if sha256(path) != source["video_sha256"]:
                raise ValueError(f"Source digest mismatch for {source['id']}")
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise ValueError(f"Unreadable video {source['id']}")
            caps[source["id"]] = cap
        for hold in manifest["holds"]:
            cam = manifest["cameras"][hold["camera"]]
            cap = caps[hold["video"]]
            if sources[hold["video"]]["player"] != hold["player"]:
                raise ValueError(f"Performer mismatch for {hold['id']}")
            offsets = [round(t - hold["center_seconds"], 2) for t in hold["frame_times"]]
            if offsets != [-.24, -.12, 0, .12, .24]:
                raise ValueError(f"Unexpected frame spacing for {hold['id']}")
            for t in hold["frame_times"]:
                cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * t)
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError(f"Missing frame at {hold['video']} {t}")
                image = prepare_rgb(crop_roi(bgr, cam)[0])
                pixels.append(image)
                rows.append({
                    "split": "confirmation", "hold": hold["id"], "player": hold["player"],
                    "recording": hold["video"], "chord": hold["chord"], "seconds": t,
                    "frame_index": round(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1,
                    "decoded_seconds": round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, 6),
                    "sha256": hashlib.sha256(image.tobytes()).hexdigest()
                })
    finally:
        for cap in caps.values():
            cap.release()
    fields = np.stack(pixels)
    if fields.shape != (150, 224, 224, 3) or fields.dtype != np.uint8:
        raise ValueError(f"Unexpected model-input batch {fields.shape}, {fields.dtype}")
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("A registered input frame was repeated")
    destination.mkdir(parents=True, exist_ok=True)
    np.save(destination / "fields.npy", fields, allow_pickle=False)
    (destination / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    return {
        "protocol_sha256": manifest["protocol_sha256"], "manifest_sha256": sha256(manifest_path),
        "fields_npy_sha256": sha256(destination / "fields.npy"),
        "rows_json_sha256": sha256(destination / "rows.json"),
        "prepared_pixels_sha256": hashlib.sha256(fields.tobytes()).hexdigest(),
        "frames": len(rows), "holds": len(manifest["holds"]), "players": len(manifest["players"])
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media_directory", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    receipt = prepare(args.media_directory, args.output_directory)
    if (HERE / "freeze.json").is_file():
        frozen = json.loads((HERE / "freeze.json").read_text())
        for key, value in receipt.items():
            if value != frozen[key]:
                raise ValueError(f"Frozen confirmation mismatch for {key}")
    print(json.dumps(receipt, indent=2))
