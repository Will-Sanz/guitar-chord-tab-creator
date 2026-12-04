"""Screen the KU photos without running a model. Run from repository root with .web-venv/bin/python."""

from collections import Counter
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import sys
import zipfile
import io

import cv2
import numpy as np
from PIL import Image, ImageDraw

from prepare import ARCHIVE, OUT, RECEIPT, ROOT, json_bytes

sys.path.insert(0, str(ROOT / "results/five_confirmation_more_2026_12_04"))
import overlap_audit as earlier


def main():
    cv2.setNumThreads(1)
    earlier.EXPANDED = ROOT / "scratch/five_expanded/five-chord-expanded.zip"
    latest_sealed = ROOT / "scratch/five_confirmation_more/five-chord-confirmation.zip"
    references = chain(earlier.previous_inputs(), earlier.frames(latest_sealed, "second_five_chord_confirmation", True))
    fields, ids, keys, source_counts = [], set(), [], Counter()
    for rgb, key in references:
        source_counts[key[0]] += 1
        fingerprint = sha256(rgb.tobytes()).hexdigest()
        if fingerprint in ids:
            continue
        ids.add(fingerprint)
        fields.append(earlier.thumbnail(rgb))
        keys.append(key)
    ph, dh = map(np.stack, zip(*(earlier.signature(field) for field in fields)))
    orb = cv2.ORB_create(nfeatures=450, edgeThreshold=8, patchSize=19, fastThreshold=10)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    descriptors, nearest, seen_originals = {}, {}, set()
    exact, flagged, stats = [], [], Counter()
    with zipfile.ZipFile(ARCHIVE) as archive:
        rows = json.loads(archive.read("rows.json"))
        for row in rows:
            uid = (row["source_pdf_page"], row["source"].split("object-")[-1])
            raw = np.asarray(Image.open(OUT / f"{uid[0]}-{uid[1]}.png").convert("RGB"))
            raw_sha = sha256(raw.tobytes()).hexdigest()
            if raw_sha in seen_originals:
                raise ValueError("Repeated KU source photograph")
            seen_originals.add(raw_sha)
            variants = [("original", raw)]
            for view in ("file", "fretboard_file"):
                variants.append((view, np.asarray(Image.open(io.BytesIO(archive.read(row[view]))).convert("RGB"))))
            for view, rgb in variants:
                for orientation, img in (("normal", rgb), ("reflected", rgb[:, ::-1])):
                    stats["evaluated_fields"] += 1
                    if sha256(img.tobytes()).hexdigest() in ids:
                        exact.append([row["source"], view, orientation])
                    thumb = earlier.thumbnail(img)
                    a, b = earlier.signature(thumb)
                    pd = earlier.POPCOUNT[ph ^ a].sum(1)
                    dd = earlier.POPCOUNT[dh ^ b].sum(1)
                    candidates = np.flatnonzero((pd <= 8) | (dd <= 5) | ((pd <= 14) & (dd <= 9)))
                    stats["strict_global_pairs"] += len(candidates)
                    order = np.argsort(pd + dd, kind="stable")[:30]
                    tk, td = orb.detectAndCompute(thumb, None)
                    if td is None:
                        raise ValueError((row["source"], "missing keypoints"))
                    for index in sorted(set(map(int, order)) | set(map(int, candidates))):
                        if index not in descriptors:
                            descriptors[index] = orb.detectAndCompute(fields[index], None)
                        rk, rd = descriptors[index]
                        if rd is None or len(rd) < 2:
                            continue
                        matches = [x for x, y in matcher.knnMatch(td, rd, k=2) if x.distance < .73 * y.distance]
                        inliers, area = 0, 0.0
                        if len(matches) >= 5:
                            aa = np.float32([tk[m.queryIdx].pt for m in matches])
                            bb = np.float32([rk[m.trainIdx].pt for m in matches])
                            _, mask = cv2.estimateAffinePartial2D(aa, bb, method=cv2.RANSAC, ransacReprojThreshold=2.5)
                            if mask is not None and mask.sum() >= 4:
                                present = mask.ravel().astype(bool)
                                inliers = int(present.sum())
                                area = min(cv2.contourArea(cv2.convexHull(z[present])) for z in (aa, bb)) / 144**2
                        witness = dict(photo=f"{uid[0]}-{uid[1]}", view=view, orientation=orientation, label=row["original_chord"],
                                       reference=keys[index], phash=int(pd[index]), dhash=int(dd[index]), inliers=inliers, area=round(area, 3))
                        if inliers >= 10 and inliers >= .45 * len(matches) and area >= .06:
                            flagged.append(witness)
                        rank = int(pd[index] + dd[index]) - min(inliers, 20), -inliers
                        if uid not in nearest or rank < nearest[uid][0]:
                            nearest[uid] = (rank, witness, thumb, fields[index])
    ordered = sorted(nearest.values(), key=lambda r: r[0])
    review = Image.new("RGB", (5 * 216, ((len(ordered) + 4) // 5) * 125), "white")
    draw = ImageDraw.Draw(review)
    for i, (_, rec, a, b) in enumerate(ordered):
        x, y = i % 5 * 216, i // 5 * 125
        for j, field in enumerate((a, b)):
            review.paste(Image.fromarray(field).resize((102, 102)), (x + 105 * j, y))
        draw.text((x + 1, y + 104), f"{rec['photo']}  {rec['phash']}/{rec['dhash']}  inliers {rec['inliers']}", fill="black")
    review.save(OUT / "nearest-historical-photos.jpg", quality=92)
    receipt = dict(archive_sha256=sha256(ARCHIVE.read_bytes()).hexdigest(), source_photo_count=len(rows),
                   distinct_prior_images=len(ids), comparisons=dict(stats), reference_input_counts=dict(source_counts),
                   exact_matches=exact, strong_affine_matches=flagged, closest_pairs=[v[1] for v in ordered],
                   method="Each source photograph and its encoded hand and fretboard crops, normal and reflected. Test exact RGB and DCT/gradient Hamming against each distinct historical image. ORB plus affine RANSAC checks all threshold hits and top 30 neighbors per field. Strong matches require 10 inliers, at least 45% consensus and at least 6% area in each image.",
                   limitation="The KU publication and other anonymous photo archives do not identify the photographed individuals. Pixel similarity screening cannot establish anonymous-player independence.")
    (RECEIPT / "overlap.json").write_bytes(json_bytes(receipt))
    print("distinct references, exact, strong, reviewed", len(ids), len(exact), len(flagged), len(ordered), flush=True)


if __name__ == "__main__":
    main()
