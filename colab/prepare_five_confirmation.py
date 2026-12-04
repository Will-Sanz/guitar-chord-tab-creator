"""Rebuild private five-chord confirmation crops from the frozen manifest and exact original videos."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from predict import crop_roi
from supervised_model import prepare_rgb


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(here, media, out):
    raw_manifest = (here / "manifest.json").read_bytes()
    manifest = json.loads(raw_manifest)
    if digest((here / "design.json").read_bytes()) != manifest["design_sha256"]:
        raise ValueError("Confirmation design changed")
    rows = []
    out.parent.mkdir(exist_ok=True, parents=True)
    temporary = out.with_suffix(".partial")
    with zipfile.ZipFile(temporary, "w") as z:
        def put(name, data):
            info = zipfile.ZipInfo(name, (2026, 12, 4, 0, 0, 0))
            info.external_attr = 0o600 << 16
            z.writestr(info, data)

        for source in manifest["sources"]:
            path = media / (source["id"] + ".mp4")
            with path.open("rb") as original:
                checksum = hashlib.sha256()
                for chunk in iter(lambda: original.read(2**20), b""):
                    checksum.update(chunk)
            if checksum.hexdigest() != source["sha256"]:
                raise ValueError(f"Source pixels changed: {source['id']}")
            cap = cv2.VideoCapture(str(path))
            try:
                for hold in [r for r in manifest["holds"] if r["source"] == source["id"]]:
                    camera = manifest["cameras"][hold["camera"]]
                    for seconds in hold["frame_times"]:
                        cap.set(cv2.CAP_PROP_POS_MSEC, seconds*1000)
                        ok, frame = cap.read()
                        if not ok:
                            raise ValueError(f"Missing frame at {seconds} for {source['id']}")
                        row = {k:v for k,v in hold.items() if k not in {"frame_times", "evidence"}}
                        row.update(seconds=seconds, split="test", pool="paired_video", paired=True)
                        for view, file_key, hash_key, pixels_key in (
                            ("hand", "file", "sha256", "rgb_sha256"),
                            ("fretboard", "fretboard_file", "fretboard_sha256", "fretboard_rgb_sha256")):
                            rgb = prepare_rgb(crop_roi(frame, camera[view])[0])
                            encoded = io.BytesIO()
                            Image.fromarray(rgb).save(encoded, format="PNG", compress_level=4)
                            name = f"photos/{len(rows):04d}-{view}.png"
                            data = encoded.getvalue()
                            put(name, data)
                            row.update({file_key:name, hash_key:digest(data), pixels_key:digest(rgb.tobytes())})
                        rows.append(row)
            finally:
                cap.release()
        put("rows.json", json.dumps(rows, sort_keys=True).encode())
        put("labels.json", json.dumps(manifest["targets"]).encode())
        put("manifest.json", raw_manifest)
    temporary.replace(out)
    print(len(rows), out.stat().st_size, digest(out.read_bytes()), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("media", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.annotations, args.media, args.out)
