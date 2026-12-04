"""Build private training photos. From repo root run screen, refine, and then package."""

from collections import Counter, defaultdict
from pathlib import Path
import argparse
import hashlib
import io
import json
import math
import re
import sys
import zipfile

import cv2
import numpy as np
import PIL
from PIL import Image, ImageDraw


OUT = Path("scratch/award_followup")
PUBLIC = Path("results/award_followup_2026_12_03/source_photos.json")
SMALL = Path("scratch/nine_goal_20261111")
TA = Path("scratch/ta_edges_20261111")
BASE = Path("scratch/eight_chord_teachers_20261109")
CURRENT = Path("scratch/award_train/fret-ten-training.zip")
CATALOG = Path("scratch/eight_chord_photos_20261109/catalogs.json")
KECK_TREE = Path("scratch/ta_feedback_20261108/keck_tree.json")
TESTS = [
    Path("scratch/award_test/frozen"),
    Path("scratch/award_confirmation/frozen"),
    Path("scratch/award_test/development_bm"),
]
LABELS = ["G", "C", "D", "A", "E", "Em", "Am", "Dm", "F", "Bm"]
PLAYERS = {
    "smallcalder": "Nathan Smallcalder collection",
    "keck": "Keck training collection",
    "dduka": "dduka guitar-chords",
}
PINS = {
    SMALL / "public_photo_inputs.npz": "dc5923087a5e7ab760d479d23eaf812a5613c335db319498d86f3dc5a49f94ac",
    SMALL / "public_photo_rows.json": "fbd67f6cd6635f1e31ac789cf1feaaee367f77b0deedb16364377e76e26fc3b2",
    TA / "inputs.npz": "de4dbc34d1afe3692a1524441fb92acda29a4ed89a6be96241558488126f02e6",
    TA / "rows.json": "9b4d5420feda5959daf4960a9e85a6ede255d02ca8f66a998288029a520a6da1",
    BASE / "inputs.npz": "5ae62178ce75270e51d01f1f88f1614b1633841f4cecc4787e966fe2dde67364",
    BASE / "rows.json": "705898d2d30024d36d36fd23a21b561c40b117d4411da4d0661b3e550470cf8f",
    CURRENT: "c812e4c33420615160ed01c4ce48c8ac9bc312be0e562851bb856608f249fac8",
    Path(
        "scratch/hf_chords_20261108/exclude_sources.json"
    ): "c736905e0f5d5d82684f772b1549348fc29ac9d2161344f03b691c27de1a13db",
    Path(
        "scratch/award_test/development_bm/fields.npy"
    ): "8f2bf5301db198cee6e9a844b89918ea11d1af936595dc156a1cdd3367eb79a9",
    Path(
        "scratch/award_test/development_bm/rows.json"
    ): "b8476f6693e356ef7274aa75b6832e2b60b7db8fc4e2861d314e2f55fca8a9bc",
    Path(
        "scratch/award_test/frozen/rows.json"
    ): "8bbde08d1c48f55131401d931128e952ea8a4ad831b98789dbdfa60c4394598b",
    Path(
        "scratch/award_confirmation/frozen/rows.json"
    ): "fe6d19c35c10d483fb5d1c8cc324c1a0311723d57cd50e61cdf7f8e393cc7b54",
    CATALOG: "56c4d5d4bc4d00e444f4f498d6c059df33045d63ebdaeed4c3aad4232b1b66f9",
    KECK_TREE: "88a116de9d24264881061b68ca0bb01dd4ce772eb905b83608e81f3638766dc4",
    TESTS[0] / "fields.npy": "c1451eaa8e3d6df15ffeb6e191a284acbf41794e350f68279b373c7239074cb8",
    TESTS[1] / "fields.npy": "207fe7e5977c54e3009ab6b3791cff5ce66aa719b11891604b9a712b3e85df2f",
}

# Original prepared-table indices, fixed by examining the private source sheets.
# Ambiguous fingers, partial frets, visible source labels, watermarks or severe blur.
# fmt: off
VISUAL_QUALITY = {
    "smallcalder": {145,237,251,304,311,320,355,357,358,359,372,396,448,601,604,616,625,631,
                    757,836,928,945,994,996,998,1071,1086,1101,1106,1147,1149,1150,1350,1365},
    "dduka": {2472,2601,2602,2604,2607,2624,2625,2639,2672,2679,2691,2698,2742,2751,2804},
    "keck": set(),
}
# These otherwise eligible photos show the same or indistinguishably similar performance,
# crop, grading or camera setup as another reviewed field of that class.
VISUAL_DUPLICATES = {
    "dduka": {2456,2459,2461,2468,2470,2473,2474,2475,2476,2477,2499,2503,2517,2537,
              2608,2612,2632,2661,2719,2727,2752,2758,2761,2764,2765,2766,2767,2770,
              2779,2780,2781,2784,2785,2787,2789,2790,2791,2795,2797,2802,2806,2808,2811,2813,2815},
    "keck": {1221,1384,1668,1684,1769,1772},
    "smallcalder": {45,50,60,89,98,103,105,109,110,136,141,254,369,403,413,422,440,450,
                    474,501,506,519,636,650,652,665,677,679,681,688,705,712,721,730,733,
                    734,737,783,784,785,848,855,857,858,859,860,872,873,875,879,891,892,897,
                    898,901,902,906,907,908,913,920,921,924,925,937,974,975,977,978,979,981,
                    1006,1007,1011,1026,1032,1043,1055,1058,1063,1064,1080,1082,1129,1134,
                    1139,1140,1224,1226,1228,1236,1239,1240,1255,1256,1268,1275,1286,1291,
                    1297,1310,1312,1341,1353,1373},
}
REJECT = {k: VISUAL_QUALITY[k] | VISUAL_DUPLICATES[k] for k in PLAYERS}
# fmt: on
POP = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
ORB = cv2.ORB_create(nfeatures=240, nlevels=5, edgeThreshold=10, patchSize=21, fastThreshold=12)
MATCH = cv2.BFMatcher(cv2.NORM_HAMMING)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def inputs(folder, file="inputs.npz"):
    with np.load(folder / file, allow_pickle=False) as archive:
        images = archive["images"]
    if images.dtype != np.uint8 or images.shape[1:] != (224, 224, 3):
        raise ValueError(f"Invalid prepared RGB fields in {folder}")
    return images


def candidates():
    base = read(BASE / "rows.json")
    source_in_fit = {(r.get("remote"), r.get("sha256")) for r in base if r.get("split") == "train"}
    blocked_groups = {
        Path(r["path"]).name.split(".rf.")[0]
        for split, _, files in read(CATALOG)
        if split != "train"
        for r in files
    }
    blocked_groups.update(read(Path("scratch/hf_chords_20261108/exclude_sources.json")))
    aliases = set()
    for manifest in ["award_test_2026_12_03", "award_confirmation_2026_12_03"]:
        table = read(Path("results") / manifest / "manifest.json")
        aliases.update(table["players"])
        aliases.update(table["players"].values())
        aliases.update(source["id"] for source in table["sources"])
    rows, skipped = [], Counter()
    small_rows = read(SMALL / "public_photo_rows.json")
    other_rows = read(TA / "rows.json")
    with zipfile.ZipFile(CURRENT) as z:
        current = json.loads(z.read("rows.json"))
    current_sources = {r["source"] for r in current}
    for dataset, src in [("smallcalder", small_rows), ("ta", other_rows)]:
        for i, r in enumerate(src):
            if dataset == "smallcalder":
                collection, role, group = "smallcalder", "new", r["group"]
                source, raw = r["member"], r["source_sha256"]
                if not r["native_alignment_available"]:
                    skipped["native hand crop unavailable"] += 1
                    continue
            else:
                collection = {"keck": "keck", "huggingface": "dduka"}.get(r.get("corpus"))
                if not collection:
                    continue
                source, raw = r["remote"], r["sha256"]
                train_prefix = "data/images/training/" if collection == "keck" else "train/"
                if (
                    r.get("benchmark") != "train"
                    or r.get("split") != "train"
                    or not source.startswith(train_prefix)
                    or r.get("view", 0) != 0
                    or r.get("augmentation", {"angle": 0, "shrink": 1, "shift": [0, 0]})
                    != {"angle": 0, "shrink": 1, "shift": [0, 0]}
                ):
                    skipped["provider split or augmentation"] += 1
                    continue
                group = r["source_group"] if collection == "dduka" else source
                if collection == "dduka" and group in blocked_groups:
                    skipped["provider held-out source or prior overlay exclusion"] += 1
                    continue
                role = "replay" if (source, raw) in source_in_fit else "new"
            if r["chord"] not in LABELS:
                skipped["outside vocabulary"] += 1
                continue
            if source in current_sources or any(a.casefold() in source.casefold() for a in aliases):
                skipped["known fitting source or known held-out creator"] += 1
                continue
            rows.append(
                dict(
                    index=i,
                    pool=collection,
                    role=role,
                    source=source,
                    group=group,
                    source_sha256=raw,
                    chord=r["chord"],
                    player=PLAYERS[collection],
                )
            )
    return rows, skipped


def perceptual(im):
    # Identical neutral-border removal and hash definitions to the two frozen holdout audits.
    delta = np.max(np.abs(im.astype(np.int16) - [124, 116, 104]), axis=2)
    y = np.flatnonzero((delta > 3).mean(axis=1) > 0.12)
    x = np.flatnonzero((delta > 3).mean(axis=0) > 0.12)
    if len(y) and len(x):
        im = im[y[0] : y[-1] + 1, x[0] : x[-1] + 1]
    gray = cv2.cvtColor(cv2.resize(im, (192, 192), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    dct = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[
        :8, :8
    ].ravel()[1:]
    grad = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits(dct > np.median(dct)), np.packbits(grad[:, 1:] > grad[:, :-1]), gray


def features(im):
    p, d, gray = perceptual(im)
    keypoints, des = ORB.detectAndCompute(gray, None)
    xy = np.asarray([k.pt for k in keypoints], dtype=np.float32).reshape(-1, 2)
    return p, d, xy, des


def geometrically_similar(a, b):
    if a[3] is None or b[3] is None or min(len(a[3]), len(b[3])) < 8:
        return False
    good = [
        p[0]
        for p in MATCH.knnMatch(a[3], b[3], k=2)
        if len(p) == 2 and p[0].distance <= 52 and p[0].distance < 0.74 * p[1].distance
    ]
    if len(good) < 8:
        return False
    left = np.array([a[2][m.queryIdx] for m in good])
    right = np.array([b[2][m.trainIdx] for m in good])
    matrix, mask = cv2.estimateAffinePartial2D(
        left, right, method=cv2.RANSAC, ransacReprojThreshold=3, maxIters=500
    )
    if matrix is None or mask is None:
        return False
    keep = mask.ravel().astype(bool)
    count = int(keep.sum())
    area = min(cv2.contourArea(cv2.convexHull(left[keep])), cv2.contourArea(cv2.convexHull(right[keep]))) / (
        192**2
    )
    return (count >= 10 and count >= 0.45 * len(good) and area >= 0.06) or (
        count >= 8 and count >= 0.65 * len(good) and area >= 0.05
    )


def all_references(ta):
    # Current training is protected against both types of candidate. Original backbone
    # fitting is protected against new material and deliberately permits marked rehearsal.
    with zipfile.ZipFile(CURRENT) as z:
        for r in json.loads(z.read("rows.json")):
            im = np.asarray(Image.open(io.BytesIO(z.read(r["file"]))).convert("RGB"))
            yield "current_" + r["split"], im, r["sha256"]
    base = inputs(BASE)
    for r, im in zip(read(BASE / "rows.json"), base, strict=True):
        yield "backbone_train" if r["split"] == "train" else "previous_development", im, None
    for r, im in zip(read(TA / "rows.json"), ta, strict=True):
        if r.get("benchmark") != "train":
            yield "previous_development", im, None
    for pool, folder in zip(["first60", "confirmation30", "supplemental_dev"], TESTS, strict=True):
        for r, im in zip(
            read(folder / "rows.json"), np.load(folder / "fields.npy", mmap_mode="r"), strict=True
        ):
            yield pool, im, r["sha256"]


def distances(table, h):
    return POP[np.bitwise_xor(table, h)].sum(1, dtype=np.uint16)


def near(p, d):
    return (p <= 8) | (d <= 5) | ((p <= 14) & (d <= 9))


def key(row):
    return row["pool"], row["group"]


def source_order(row):
    return digest(("fret-source-photos-v1\0" + row["pool"] + "/" + row["source"]).encode())


def screen():
    for path, expected in PINS.items():
        if file_hash(path) != expected:
            raise ValueError(f"Pinned inputs changed: {path}")
    rows, skipped = candidates()
    small = inputs(SMALL, "public_photo_inputs.npz")
    ta = inputs(TA)
    pix = [small[r["index"]] if r["pool"] == "smallcalder" else ta[r["index"]] for r in rows]
    hashes, mirror, ref_features, ref_pools = [], [], [], []
    by_hash, reference_counts, unique_hashes = defaultdict(set), Counter(), set()
    for pool, im, expected in all_references(ta):
        sha = digest(im.tobytes())
        if expected is not None and sha != expected:
            raise ValueError("Reference pixel hash mismatch")
        by_hash[sha].add(pool)
        reference_counts[pool] += 1
        if sha in unique_hashes:
            continue
        unique_hashes.add(sha)
        ref_features.append(features(im))
        ref_pools.append(sha)
    print("Loaded comparison images", dict(reference_counts), flush=True)
    for im in pix:
        hashes.append(digest(im.tobytes()))
        mirror.append(digest(im[:, ::-1].tobytes()))
    candidate_f = [features(im) for im in pix]
    reflected = [features(im[:, ::-1]) for im in pix]
    allf = ref_features + candidate_f
    ph = np.stack([f[0] for f in allf])
    dh = np.stack([f[1] for f in allf])
    off = len(ref_features)
    all_ref = np.arange(off)
    public_refs = np.array([i for i, h in enumerate(ref_pools) if by_hash[h] != {"backbone_train"}])
    problem = {}
    pair_near = defaultdict(set)
    labels_by = defaultdict(set)
    for r in rows:
        labels_by[r["source_sha256"]].add(r["chord"])
        labels_by[key(r)].add(r["chord"])
    for i, (r, im) in enumerate(zip(rows, pix, strict=True)):
        ref = public_refs if r["role"] == "replay" else all_ref
        existing = by_hash.get(hashes[i], set()) | by_hash.get(mirror[i], set())
        if r["role"] == "replay":
            existing -= {"backbone_train"}
        if existing or len(labels_by[key(r)]) > 1 or len(labels_by[r["source_sha256"]]) > 1:
            problem[i] = "reference exact pixels or conflicting annotation"
        for orientation, f in [(0, candidate_f[i]), (1, reflected[i])]:
            p, d = distances(ph, f[0]), distances(dh, f[1])
            if np.any(near(p[ref], d[ref])):
                problem[i] = "reference perceptual near-match"
            # Search the nearest global signatures for a geometrically consistent recrop.
            total = p[ref] + d[ref]
            nearest = ref[np.argpartition(total, min(3, len(total) - 1))[:3]]
            if i not in problem and any(
                p[j] + d[j] <= 49 and geometrically_similar(f, allf[j]) for j in nearest
            ):
                problem[i] = "reference local geometry"
            within = np.flatnonzero(near(p[off:], d[off:]))
            for j in within:
                if i == j:
                    continue
                if rows[j]["chord"] != r["chord"]:
                    problem[i] = problem[j] = "visually similar conflicting labels"
                else:
                    pair_near[i].add(int(j))
                    pair_near[j].add(i)
    # Search local features independently of global hashes for recropped copies of
    # the two video test cohorts. Each held shape is represented by its center frame.
    lengths = [len(f[3]) if f[3] is not None else 0 for f in candidate_f]
    offsets = np.cumsum(lengths)
    index = cv2.FlannBasedMatcher(
        dict(algorithm=6, table_number=9, key_size=16, multi_probe_level=1), dict(checks=64)
    )
    index.add([np.ascontiguousarray(np.concatenate([f[3] for f in candidate_f if f[3] is not None]))])
    index.train()
    for folder in TESTS[:2]:
        for im in np.load(folder / "fields.npy", mmap_mode="r")[2::5]:
            for v in (im, im[:, ::-1]):
                f = features(v)
                if f[3] is None:
                    continue
                votes = Counter()
                for arr in index.knnMatch(f[3], k=6):
                    if arr:
                        votes.update(
                            {
                                int(np.searchsorted(offsets, m.trainIdx, side="right"))
                                for m in arr
                                if m.distance <= min(47, arr[0].distance + 7)
                            }
                        )
                for j, _ in votes.most_common(10):
                    if geometrically_similar(f, candidate_f[j]):
                        problem[j] = "test hold local geometry"
    print("Near-match screen finished", Counter(problem.values()), flush=True)
    accepted = []
    selected = set()
    selected_hashes = set()
    group_seen = set()
    quota = Counter()
    for i in sorted(range(len(rows)), key=lambda n: source_order(rows[n])):
        r = rows[i]
        bucket = (r["role"], r["pool"], r["chord"])
        cap = 60 if r["role"] == "replay" else 80
        if i in problem:
            skipped[problem[i]] += 1
            continue
        if quota[bucket] >= cap:
            skipped["per-class cap"] += 1
            continue
        if (
            key(r) in group_seen
            or hashes[i] in selected_hashes
            or mirror[i] in selected_hashes
            or pair_near[i] & selected
        ):
            skipped["repeated training capture"] += 1
            continue
        if accepted:
            ids = np.array(accepted)
            ref = off + ids
            repeated = False
            for f in [candidate_f[i], reflected[i]]:
                p, d = distances(ph[ref], f[0]), distances(dh[ref], f[1])
                nearest = np.argsort(p + d)[:3]
                if any(p[k] + d[k] <= 49 and geometrically_similar(f, candidate_f[ids[k]]) for k in nearest):
                    repeated = True
                    break
            if repeated:
                skipped["training local geometry"] += 1
                continue
        rows[i]["sha256"] = hashes[i]
        accepted.append(i)
        selected.add(i)
        group_seen.add(key(r))
        selected_hashes.add(hashes[i])
        quota[bucket] += 1
    roster = [rows[i] for i in accepted]
    write(
        OUT / "screened.json",
        dict(
            rows=roster,
            screened=len(rows),
            exclusions=dict(skipped),
            reference_input_counts=dict(reference_counts),
            unique_reference_images=len(ref_features),
            near_match_rules="Perceptual Hamming <=8, gradient <=5, or perceptual <=14 and gradient <=9 in either orientation. ORB plus affine RANSAC verifies nearest signatures and independent held-out retrieval.",
        ),
    )
    ordered = sorted(
        accepted, key=lambda i: (rows[i]["pool"], LABELS.index(rows[i]["chord"]), rows[i]["index"])
    )
    for page, start in enumerate(range(0, len(ordered), 72)):
        ids = ordered[start : start + 72]
        sheet = Image.new("RGB", (8 * 119, math.ceil(len(ids) / 8) * 128), (28, 29, 32))
        draw = ImageDraw.Draw(sheet)
        for k, i in enumerate(ids):
            x = k % 8 * 119
            y = k // 8 * 128
            sheet.paste(Image.fromarray(pix[i]).resize((108, 108)), (x, y))
            r = rows[i]
            draw.text((x + 1, y + 109), f"{r['pool'][:2]} {r['index']} {r['chord']}", fill="white")
        sheet.save(OUT / f"source-review-{page:02d}.jpg", quality=91)
    print("Screened", len(roster), "candidates for visual review", flush=True)


def refine():
    """Search for recrops and rotated copies across pools, independent of image hashes."""
    rows = read(OUT / "screened.json")["rows"]
    small = inputs(SMALL, "public_photo_inputs.npz")
    ta = inputs(TA)
    items = [small[r["index"]] if r["pool"] == "smallcalder" else ta[r["index"]] for r in rows]
    allowed_old = {}
    frames = []
    seen = {}
    for pool, im, expected in all_references(ta):
        h = expected or digest(im.tobytes())
        if h not in seen:
            seen[h] = len(frames)
            frames.append(features(im))
        i = seen[h]
        allowed_old[i] = allowed_old.get(i, True) and pool == "backbone_train"
    nold = len(frames)
    frames.extend(features(im) for im in items)
    offsets = np.cumsum([len(f[3]) if f[3] is not None else 0 for f in frames])
    matcher = cv2.FlannBasedMatcher(
        dict(algorithm=6, table_number=8, key_size=16, multi_probe_level=1), dict(checks=48)
    )
    matcher.add([np.ascontiguousarray(np.concatenate([f[3] for f in frames if f[3] is not None]))])
    matcher.train()
    remove = {}
    similar = defaultdict(set)
    print(f"Checking {len(rows)} prospective photos against {nold} distinct reference images", flush=True)
    for i, (r, im) in enumerate(zip(rows, items, strict=True)):
        if i and i % 100 == 0:
            print(f"Checked {i} of {len(rows)} prospective photos", flush=True)
        for f in [frames[nold + i], features(im[:, ::-1])]:
            if f[3] is None:
                continue
            votes = Counter()
            for ns in matcher.knnMatch(f[3][:90], k=9):
                ids = set()
                for m in ns:
                    j = int(np.searchsorted(offsets, m.trainIdx, side="right"))
                    if j == nold + i or (j < nold and r["role"] == "replay" and allowed_old[j]):
                        continue
                    if m.distance <= 48:
                        ids.add(j)
                votes.update(ids)
            for j, _ in votes.most_common(7):
                if not geometrically_similar(f, frames[j]):
                    continue
                if j < nold:
                    remove[i] = "recrop of protected image"
                elif rows[j - nold]["chord"] != r["chord"]:
                    remove[i] = remove[j - nold] = "conflicting chord on similar image"
                else:
                    similar[i].add(j - nold)
                    similar[j - nold].add(i)
    retained = set()
    for i in sorted(range(len(rows)), key=lambda i: source_order(rows[i])):
        if i in remove:
            continue
        if similar[i] & retained:
            remove[i] = "near-copy of selected training image"
        else:
            retained.add(i)
    rejected = [
        dict(pool=rows[i]["pool"], index=rows[i]["index"], reason=v) for i, v in sorted(remove.items())
    ]
    write(OUT / "local-review.json", rejected)
    print(
        "Additional independent local-feature exclusions",
        len(rejected),
        Counter(r["reason"] for r in rejected),
        flush=True,
    )


def package():
    audit = read(OUT / "screened.json")
    small = inputs(SMALL, "public_photo_inputs.npz")
    ta = inputs(TA)
    examined = len(audit["rows"])
    local_review = read(OUT / "local-review.json")
    geometry_rejected = {(r["pool"], r["index"]) for r in local_review}
    original_fit_raw = {
        r["sha256"] for r in read(BASE / "rows.json") if r.get("sha256") and r["split"] == "train"
    }
    protected_raw = {
        r.get("sha256") or r.get("image_sha256")
        for r in read(TA / "rows.json")
        if r.get("benchmark") != "train"
    }
    protected_raw.update(r["sha256"] for r in read(Path("scratch/award_train/bm_public.json")))
    authors = Path("scratch/award_train/anand-v1.zip")
    if file_hash(authors) != "1a6e8afe45165b66316c8e8c23802025f6b775f2ea2eb4269182f7da455f0414":
        raise ValueError("Changed Anand training archive")
    with zipfile.ZipFile(CURRENT) as z, zipfile.ZipFile(authors) as author_zip:
        for row in json.loads(z.read("rows.json")):
            source = row["source"]
            if source.startswith("training_data/train/"):
                protected_raw.add(digest(author_zip.read(source)))
            elif source.startswith("Albert/"):
                protected_raw.add(
                    file_hash(
                        Path("scratch/finger_fret_20261108/albert_data") / source.removeprefix("Albert/")
                    )
                )
    selected_raw = set()
    excluded_raw = 0
    # The Smallcalder timestamped photos include near-continuous webcam bursts.
    # Even movements that pass the image-duplication screen get only one row per burst.
    capture_times = defaultdict(list)
    for item in read(SMALL / "public_photo_rows.json"):
        match = re.search(r"_(\d{13})\.", item["member"])
        if match:
            capture_times[item["chord"]].append((int(match[1]), item["member"]))
    burst_by_source = {}
    for chord, times in capture_times.items():
        previous = -100000
        start = 0
        for timestamp, member in sorted(times):
            if timestamp - previous > 15000:
                start = timestamp
            burst_by_source[member] = (chord, start)
            previous = timestamp
    used_bursts = set()
    excluded_bursts = 0
    tree = read(KECK_TREE)
    if (
        file_hash(KECK_TREE) != PINS[KECK_TREE]
        or tree["sha"] != "4119743ef90f8769a950e15a9a3e6967e476ebcc"
        or tree["truncated"]
    ):
        raise ValueError("Unexpected Keck provider tree")
    provider = [
        item for item in tree["tree"] if item["type"] == "blob" and item["path"].startswith("data/images/")
    ]
    training_blobs = {
        item["path"]: item["sha"] for item in provider if item["path"].startswith("data/images/training/")
    }
    reserved_blobs = {item["sha"] for item in provider if item["path"] not in training_blobs}
    reserved_files = {
        Path(item["path"]).parts[-2:] for item in provider if item["path"] not in training_blobs
    }
    rows = []
    counts = defaultdict(Counter)
    ids = set()
    pixels = set()
    path = OUT / "source-photos.zip"
    incomplete = OUT / "source-photos.building.zip"
    with zipfile.ZipFile(incomplete, "w", compression=zipfile.ZIP_STORED) as z:

        def put(name, data):
            entry = zipfile.ZipInfo(name, date_time=(2026, 12, 3, 0, 0, 0))
            z.writestr(entry, data)

        for r in audit.pop("rows"):
            if r["index"] in REJECT[r["pool"]] or (r["pool"], r["index"]) in geometry_rejected:
                continue
            raw = r["source_sha256"]
            if (
                raw in protected_raw
                or raw in selected_raw
                or (r["role"] == "new" and raw in original_fit_raw)
            ):
                excluded_raw += 1
                continue
            burst = burst_by_source.get(r["source"])
            if r["pool"] == "dduka":
                session = re.match(r"frame_(\d{4}-\d\d-\d\d \d\d:\d\d):", r["group"])
                if session:
                    burst = ("dduka", r["chord"], session[1])
                elif re.fullmatch(r"frame_\d+\.jpg", r["group"]):
                    burst = ("dduka", r["chord"], "unidentified clip")
            if burst is not None:
                if burst in used_bursts:
                    excluded_bursts += 1
                    continue
                used_bursts.add(burst)
            if r["pool"] == "keck" and (
                r["source"] not in training_blobs
                or training_blobs[r["source"]] in reserved_blobs
                or Path(r["source"]).parts[-2:] in reserved_files
            ):
                raise ValueError("A Keck source is shared with a provider evaluation partition")
            im = small[r["index"]] if r["pool"] == "smallcalder" else ta[r["index"]]
            if digest(im.tobytes()) != r["sha256"] or r["sha256"] in pixels or key(r) in ids:
                raise ValueError("Changed or repeated screened field")
            ids.add(key(r))
            pixels.add(r["sha256"])
            selected_raw.add(raw)
            f = f"images/{len(rows):05d}.png"
            buf = io.BytesIO()
            Image.fromarray(im).save(buf, format="PNG", compress_level=3)
            put(f, buf.getvalue())
            rows.append(
                dict(
                    file=f,
                    split="train",
                    pool=r["pool"],
                    role=r["role"],
                    player=r["player"],
                    hold=r["pool"] + "/" + r["group"],
                    chord=r["chord"],
                    source=r["source"],
                    source_sha256=r["source_sha256"],
                    sha256=r["sha256"],
                )
            )
            counts[r["role"] + "/" + r["pool"]][r["chord"]] += 1
        put("rows.json", json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode())
    covered = [c for c in LABELS if any(r["chord"] == c for r in rows)]
    preview = Image.new("RGB", (len(covered) * 116, len(PLAYERS) * 2 * 132), (28, 29, 32))
    draw = ImageDraw.Draw(preview)
    displayed = Counter()
    protected_pixels = set()
    final_p, final_d = [], []
    with zipfile.ZipFile(incomplete) as z:
        if z.testzip() is not None:
            raise ValueError("Unreadable private training archive")
        for r in rows:
            im = np.asarray(Image.open(io.BytesIO(z.read(r["file"]))).convert("RGB"))
            if im.shape != (224, 224, 3) or digest(im.tobytes()) != r["sha256"]:
                raise ValueError("Packaged pixels changed")
            for v in (im, im[:, ::-1]):
                protected_pixels.add(digest(v.tobytes()))
                p, d, _ = perceptual(v)
                final_p.append(p)
                final_d.append(d)
            cell = (r["pool"], r["chord"])
            if displayed[cell] < 2:
                x = covered.index(r["chord"]) * 116
                y = (2 * list(PLAYERS).index(r["pool"]) + displayed[cell]) * 132
                preview.paste(Image.fromarray(im).resize((108, 108)), (x, y))
                draw.text((x, y + 110), f"{r['pool']} {r['chord']}", fill="white")
                displayed[cell] += 1
    preview_path = OUT / "source-photos-final-review.jpg"
    preview.save(preview_path, quality=92)
    verified = {}
    for tag, folder in zip(["first_60", "confirmation_30"], TESTS[:2], strict=True):
        fields = np.load(folder / "fields.npy", mmap_mode="r")
        best_p, best_d = 63, 64
        p_table, d_table = np.stack(final_p), np.stack(final_d)
        for im in fields:
            p, d, _ = perceptual(im)
            pd, dd = distances(p_table, p), distances(d_table, d)
            if digest(im.tobytes()) in protected_pixels or np.any(near(pd, dd)):
                raise ValueError("Final ZIP images overlap a protected holdout")
            best_p = min(best_p, int(pd.min()))
            best_d = min(best_d, int(dd.min()))
        verified[tag] = dict(
            frames=len(fields),
            pairs_per_orientation=len(fields) * len(rows),
            min_perceptual_hamming=best_p,
            min_gradient_hamming=best_d,
            exact_or_perceptual_flags=0,
        )
    incomplete.replace(path)
    public = dict(
        archive=path.name,
        archive_sha256=file_hash(path),
        bytes=path.stat().st_size,
        images=len(rows),
        recipe_sha256=file_hash(Path(__file__)),
        library_versions={
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "pillow": PIL.__version__,
        },
        counts_by_role=dict(Counter(r["role"] for r in rows)),
        counts_by_role_and_archive=dict(counts),
        review_exclusions={k: sorted(v) for k, v in REJECT.items()},
        private_visual_review={
            "contact_sheets": {p.name: file_hash(p) for p in sorted(OUT.glob("source-review-*.jpg"))},
            "fields_examined": examined,
            "accepted_sample_sheet": preview_path.name,
            "accepted_sample_sheet_sha256": file_hash(preview_path),
            "quality_or_written_cue_ids": {k: sorted(v) for k, v in VISUAL_QUALITY.items()},
            "questionable_repeat_ids": {k: sorted(v) for k, v in VISUAL_DUPLICATES.items()},
        },
        additional_local_feature_exclusions=dict(Counter(r["reason"] for r in local_review)),
        same_webcam_burst_exclusions=excluded_bursts,
        additional_raw_source_exclusions=excluded_raw,
        source_capture_groups="One canonical provider photograph per source stem. Adjacent Smallcalder timestamps within 15 seconds form a single capture burst. dduka video-frame stems from the same dated minute or unidentified numbered clip contribute one example per chord.",
        provider_images="Keck and dduka use only provider training partitions and the identity view from the archived inputs. dduka distributes Roboflow-exported JPEGs. Each surviving original-capture stem contributes one provider file. Unprocessed camera originals and person IDs are unavailable for those exports.",
        source_order_seed="fret-source-photos-v1",
        pins={str(k): v for k, v in PINS.items()},
        screen=audit,
        source_attribution={
            "smallcalder": "Nathan Smallcalder, Kaggle Guitar Chords Dataset v1, ODbL/Database Contents reported",
            "keck": "Manuel Keck, Guitar_Chord_Classifier, revision 4119743ef90f8769a950e15a9a3e6967e476ebcc",
            "dduka": "dduka/guitar-chords, revision 4781653699f22293e7ee6109871565595737b1a5",
        },
        source_urls={
            "smallcalder": "https://www.kaggle.com/datasets/nathansmallcalder/guitar-chords-dataset",
            "keck": "https://github.com/manuelkeck/Guitar_Chord_Classifier/tree/4119743ef90f8769a950e15a9a3e6967e476ebcc",
            "dduka": "https://huggingface.co/datasets/dduka/guitar-chords/tree/4781653699f22293e7ee6109871565595737b1a5",
        },
        protected_holdouts={
            "verified_on_reopened_zip_images": verified,
            "accepted_exact_or_perceptual_flags": 0,
            "accepted_local_geometry_flags": 0,
            "orientations": ["original", "horizontal reflection"],
        },
        comparisons="All current fitting and development images, the selected backbone's development, additional archived development, and both hold tests were protected. The backbone training inventory was additionally protected for new candidates.",
        lineage="New is relative to the selected backbone and current fitting package. Smallcalder was explored in a separate historical branch. Replay indicates the exact raw image was previously used to fit the selected backbone.",
        identity="One source vote per photo archive. Named test channels, recordings and matching or near-matching images were excluded. The photo archives do not identify every contributor, so residual person-level overlap remains unresolved.",
        usage="Private fitting only. All test and development images remain outside this ZIP.",
    )
    PUBLIC.parent.mkdir(parents=True, exist_ok=True)
    write(PUBLIC, public)
    print(
        json.dumps(
            {k: public[k] for k in ("images", "bytes", "archive_sha256", "counts_by_role_and_archive")},
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["screen", "refine", "package"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(581)
    {"screen": screen, "refine": refine, "package": package}[args.stage]()
