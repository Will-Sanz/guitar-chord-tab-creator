"""Prepare a private, paired-view Colab input from previously annotated development data.

Run from the repository root with the project's web Python environment. No model runs.
"""
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predict import crop_roi
from supervised_model import prepare_rgb

LABELS = ["C", "D", "E", "Em", "G"]
CONTROLS = {"A", "Am", "Bm", "Dm", "F"}
VIDEO = Path("scratch/nine_goal_20261111")
OUTPUT = Path("scratch/five_chord")
EVIDENCE = Path("results/five_chord_2026_12_04")
TEN = Path("scratch/award_train/fret-ten-training.zip")
SUPPLEMENT = Path("scratch/award_followup/source-photos.zip")
BACKBONE = Path("results/eight_chord_teachers_2026_11_09/finetuned.pt")
PINNED = {
    TEN: "c812e4c33420615160ed01c4ce48c8ac9bc312be0e562851bb856608f249fac8",
    SUPPLEMENT: "a1c4d516b6114bdec1868d864fe8e3cfe95ba8f3f289643f70dd781a442c02b7",
    BACKBONE: "49d8476632c5544f9d6bd430b83706ce8a8effedc474a1475536106ee835d8fc",
}
VALIDATION = {"UCjHMWH0YwQ1Fq3wvBc2ClAw", "UCXXQ3tERFmoYgybIvI-cU_g"}
EXCLUDED = {"UCLvXPtVg7oX9MgqtS8OQkTw", "UCHXRI5tkKvRuHIEBIJujmvA",
            "UCPaFLuppmN6jPfMVzOn85FA", "UCg3Z08idemId6vMEODhA8Bg",
            "UCeH_D2ygm8b1jm1lLbEbDzg", "UCZviKjIaKxi-qDfyRpcD_2w"}

# Normalized hand and fretboard rectangles in one camera view. Source pixels were
# inspected before preparing the package. Each setup uses the same rule for all labels.
# Separate cameras in one split-screen source are never used as the two views.
CAMERAS = {
    "andy7": ((.54,.12,.989,.643), (.405,.015,.997,.65)),
    "jacob": ((.785,.701,.975,.978), (.618,.688,.997,.994)),
    "jacob_left": ((.630,.69,.814,.969), (.505,.605,.829,.992)),
    "jared14": ((.604,.310,.995,.985), (.466,.115,.997,.995)),
    "yb": ((.756,.068,.981,.372), (.626,.046,.989,.373)),
    "tamil": ((.586,.572,.964,.975), (.353,.572,.995,.959)),
    "albert": ((.674,.384,.887,.716), (.490,.313,.966,.736)),
    "rob_swift": ((.508,.346,.878,.976), (.453,.223,.993,.980)),
    "owen_gmm": ((.655,.605,.901,.927), (.399,.584,.901,.927)),
    "justin_sandercoe": ((.565,.184,.947,.967), (.511,.122,.995,.971)),
    "tom_godfrey": ((.349,.445,.552,.805), (.267,.425,.591,.851)),
    "hal_stead": ((.594,.299,.892,.864), (.350,.221,.977,.879)),
    "dave_closeup": ((.222,.238,.648,.965), (.013,.140,.651,.981)),
    "dave_practice": ((.674,.476,.902,.837), (.375,.447,.993,.872)),
}


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024*1024), b""):
            h.update(part)
    return h.hexdigest()


def metadata():
    found = {}
    for row in read(Path("scratch/ta_edges_20261111/rows.json")):
        if row.get("benchmark") != "train" or row.get("view", 0) != 0 or "seconds" not in row:
            continue
        player = row["instructor_id"]
        if player.startswith("video_player_"):
            path = Path(f"scratch/eight_chord_videos_20261109/videos/video{row['video_number']}.mov")
            camera = "albert"
        elif player == "rob_swift":
            path, camera = Path("scratch/eight_chord_tutorials_20261109/swift.webm"), player
        else:
            path = Path(row.get("video", ""))
            camera = row.get("setup_id", player)
            if player == "tom_godfrey":
                camera = player
                path = Path("scratch/supervised_sources/h-Riif23Q1M.mp4")
            elif player == "dave_ruchpaul":
                camera = "dave_closeup" if row["hand_roi"][0] < .4 else "dave_practice"
            elif player == "hal_stead":
                camera = player
        if camera in CAMERAS and path.is_file():
            found[row["hold_id"], round(row["seconds"], 4)] = path, camera, row.get("frame")

    for name in ("licensed_expanded", "yb", "minor_F"):
        for row in read(VIDEO / (name + "_rows.json")):
            camera = row["corpus"]
            if name == "yb":
                raw, camera = ("ybF" if row["chord"] == "F" else "yb_" + row["chord"]), "yb"
            elif name == "minor_F":
                raw = row["source"]
            else:
                raw = camera
            if camera == "jacob" and row["roi"][0] < .6:
                camera = "jacob_left"
            if camera in CAMERAS:
                found[row["hold_id"], round(row["seconds"], 4)] = VIDEO / (raw + ".mp4"), camera, None
    return found


def video_rows(archive):
    existing = {x["sha256"]: x for x in json.loads(archive.read("rows.json"))
                if x["split"] in {"train", "validation"} and x["pool"] == "project"}
    annotations = metadata()
    grouped = defaultdict(list)
    for rec in read(Path("scratch/final_colab/rows.json")):
        if rec["split"] not in {"legacy", "additional", "validation"} or rec["player"] in EXCLUDED:
            continue
        row = existing.get(rec["sha256"])
        key = rec["hold"], round(rec["seconds"], 4)
        if not row or key not in annotations or row["chord"] not in set(LABELS) | CONTROLS:
            continue
        split, player, chord = row["split"], row["player"], row["chord"]
        if (player in VALIDATION) != (split == "validation"):
            raise ValueError(f"Unregistered split for {player}")
        path, camera, frame = annotations[key]
        grouped[split, player, chord, row["hold"]].append(
            dict(split=split, player=player, hold=row["hold"], source=row["source"], original_chord=chord,
                 chord=chord if chord in LABELS else "other", seconds=rec["seconds"], path=path,
                 camera=camera, frame=frame, pool="paired_video"))
    per_class = defaultdict(list)
    for group in grouped:
        per_class[group[:3]].append(group)
    selected = []
    for (split, player, chord), groups in sorted(per_class.items()):
        # Sample across holds first. Several adjacent fields of one hold count as one vote.
        cap = 4 if chord in LABELS else 1
        for group in sorted(groups, key=lambda g: sha(repr(g).encode()))[:cap]:
            frames = sorted(grouped[group], key=lambda x: x["seconds"])
            count = min(len(frames), 5 if split == "validation" else 3)
            for index in np.unique(np.linspace(0, len(frames)-1, count).round().astype(int)):
                selected.append(frames[index])
    return sorted(selected, key=lambda x: (str(x["path"]), x["seconds"]))


def photo_rows(archive, supplement):
    grouped = defaultdict(list)
    for z, admitted in [(archive, {"published"}), (supplement, {"smallcalder", "dduka"})]:
        for row in json.loads(z.read("rows.json")):
            if row["split"] == "train" and row["pool"] in admitted and row["chord"] in LABELS:
                grouped[row["pool"], row["chord"]].append((row, z))
    for (pool, _), items in sorted(grouped.items()):
        cap = {"published": 40, "smallcalder": 20, "dduka": 10}[pool]
        seen = set()
        for row, z in sorted(items, key=lambda t: sha(t[0]["source"].encode())):
            if row["hold"] in seen:
                continue
            raw = z.read(row["file"])
            image = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
            if image.shape != (224, 224, 3) or sha(image.tobytes()) != row["sha256"]:
                raise ValueError(f"Photo integrity failed for {row['source']}")
            seen.add(row["hold"])
            yield dict(split="train", player=row["player"], hold=row["hold"], source=row["source"],
                       original_chord=row["chord"], chord=row["chord"], pool=pool), image
            if len(seen) == cap:
                break


def put(z, name, raw):
    # Stable ZIP directory headers make independent reruns byte-for-byte comparable.
    item = zipfile.ZipInfo(name, date_time=(2026, 12, 3, 0, 0, 0))
    item.external_attr = 0o600 << 16
    z.writestr(item, raw, compress_type=zipfile.ZIP_STORED)


def png(image):
    raw = io.BytesIO()
    Image.fromarray(image).save(raw, format="PNG", compress_level=4)
    return raw.getvalue()


def summarize(rows):
    out = {}
    for split in ("train", "validation"):
        out[split] = {}
        for label in LABELS + ["other"]:
            part = [r for r in rows if r["split"] == split and r["chord"] == label]
            video = [r for r in part if r["paired"]]
            out[split][label] = dict(frames=len(part), paired_frames=len(video),
                paired_holds=len({(r["player"], r["hold"]) for r in video}),
                identified_video_players=sorted({r["player"] for r in video}),
                shared_photo_fields=len(part)-len(video))
    return out


def main():
    OUTPUT.mkdir(exist_ok=True, parents=True)
    EVIDENCE.mkdir(exist_ok=True, parents=True)
    for path, expected in PINNED.items():
        if file_sha(path) != expected:
            raise ValueError(f"Pinned input changed: {path}")
    target = OUTPUT / "five-chord-inputs.zip"
    pending = OUTPUT / "five-chord-inputs.partial"
    rows, source_files, seen, preview, pixel_splits = [], {}, set(), {}, {}
    with ExitStack() as stack:
        archive = stack.enter_context(zipfile.ZipFile(TEN))
        supplement = stack.enter_context(zipfile.ZipFile(SUPPLEMENT))
        out = stack.enter_context(zipfile.ZipFile(pending, "w"))

        def add(meta, hand, board=None):
            paired = board is not None
            board = board if paired else hand
            digests = tuple(sha(image.tobytes()) for image in (hand, board))
            if any(d in pixel_splits and pixel_splits[d] != meta["split"] for d in digests):
                raise ValueError("An identical frame crosses train and development")
            if digests in seen:
                return
            for digest in digests:
                pixel_splits[digest] = meta["split"]
            seen.add(digests)
            name = f"photos/{len(rows):05d}"
            hand_bytes = png(hand)
            put(out, name+"-hand.png", hand_bytes)
            board_file, board_digest = name+"-hand.png", sha(hand_bytes)
            if paired:
                if digests[0] == digests[1]:
                    raise ValueError(f"Accepted identical paired crops: {meta['hold']}")
                board_file, board_bytes = name+"-fretboard.png", png(board)
                put(out, board_file, board_bytes)
                board_digest = sha(board_bytes)
                preview.setdefault((meta["camera"], meta["original_chord"]), (hand, board))
            rows.append(dict(**meta, file=name+"-hand.png", fretboard_file=board_file,
                sha256=sha(hand_bytes), fretboard_sha256=board_digest, rgb_sha256=digests[0],
                fretboard_rgb_sha256=digests[1], paired=paired, has_paired_views=paired,
                view_kind="paired_video" if paired else "common_auxiliary"))

        for record in video_rows(archive):
            rec = record.copy()
            path = rec.pop("path")
            if path not in source_files:
                if source_files:
                    capture.release()
                capture = cv2.VideoCapture(str(path))
                if not capture.isOpened():
                    raise ValueError(f"Unreadable original {path}")
                source_files[path] = file_sha(path)
            frame = rec.pop("frame")
            if frame is None:
                capture.set(cv2.CAP_PROP_POS_MSEC, 1000*rec["seconds"])
            else:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, raw = capture.read()
            if not ok:
                raise ValueError(f"Missing frame {path} at {rec['seconds']}")
            hand_rect, board_rect = CAMERAS[rec["camera"]]
            rec.update(source_video_sha256=source_files[path], hand_roi=hand_rect, fretboard_roi=board_rect)
            add(rec, prepare_rgb(crop_roi(raw, hand_rect)[0]), prepare_rgb(crop_roi(raw, board_rect)[0]))
        capture.release()
        for row, image in photo_rows(archive, supplement):
            add(row, image)
        for key in ("player", "source", "hold"):
            splits = defaultdict(set)
            for row in rows:
                splits[row[key]].add(row["split"])
            if any(len(v) > 1 for v in splits.values()):
                raise ValueError(f"{key} crosses a split")
        counts = summarize(rows)
        for label in LABELS:
            if set(counts["validation"][label]["identified_video_players"]) != VALIDATION:
                raise ValueError(f"Incomplete known dev teachers for {label}")
            if len(counts["train"][label]["identified_video_players"]) < 2:
                raise ValueError(f"Training lacks multiple identified people for {label}")
        prep = dict(labels=LABELS, counts=counts, rows=len(rows), photo_counts=dict(Counter(
            r["pool"] for r in rows if not r["paired"])), input_sha256={str(k):v for k,v in PINNED.items()},
            camera_rois=CAMERAS, raw_video_sha256={str(k):v for k,v in source_files.items()},
            primary_review="Same frame and camera for both crops. Hand emphasizes fingers. Fretboard includes adjacent neck and nut where visible. Lower-resolution crops preserve native information. Both views use identical 224px aspect-preserving RGB letterboxing. YB uses the close-up inset for both.",
            sample_rule="Up to four registered target holds per training video player/class and one per named outside-vocabulary class. Stable hashed hold selection. Up to three source fields per training hold; five per development hold. Shared archive photos use one source vote per unresolved collection.",
            development="Jared and YBPlaysMusic are known development teachers previously used for model selection. They are disjoint from named present training people and the listed warm-start training people. Anonymous archive identities cannot be independently certified.",
            exclusions="Only train/validation rows. Historical samples and both independent test cohorts are excluded. No input pixels or results from either independent test are read. Tony Valley's low-resolution shots place the written chord too close to the fretting hand and were excluded.",
            attribution={"per_source":"See source_attribution.json inside the private package.",
                "legacy":"Original prior project training videos retain classroom-only provenance restrictions. Do not distribute private crops, contact sheets or this ZIP.",
                "photos":"Jasraj Anand, Nikshith Menta, Sara Cortez, five-class guitar fretboard crop dataset, CC BY-SA 4.0, training partition only. Four of these classes match. E is supplied separately.",
                "supplement":"Smallcalder and dduka training photos retain the source-specific terms recorded in source_photos.json."})
        attribution = dict(videos=read(Path("scratch/final_colab/sources.json")),
            photos={k:v for k,v in read(Path("results/award_followup_2026_12_03/source_photos.json")).items()
                    if k in {"source_attribution", "source_urls"}},
            anand="https://www.kaggle.com/datasets/jasraj312/guitar-chords-fretboard-crop-dataset-5-classes")
        for name, obj in [("rows.json", rows), ("labels.json", LABELS), ("preparation.json", prep),
                          ("source_attribution.json", attribution)]:
            put(out, name, json.dumps(obj, sort_keys=True).encode())
        put(out, "website-backbone.pt", BACKBONE.read_bytes())
    pending.replace(target)
    for page, start in enumerate(range(0, len(preview), 25)):
        entries = sorted(preview.items())[start:start+25]
        sheet = Image.new("RGB", (5*184, ((len(entries)+4)//5)*112), "white")
        draw = ImageDraw.Draw(sheet)
        for i, ((camera, label), (hand, board)) in enumerate(entries):
            x, y = i%5*184, i//5*112
            for j, field in enumerate((hand, board)):
                sheet.paste(Image.fromarray(field).resize((90,90)), (x+90*j,y))
            draw.text((x+2,y+91), camera+" / "+label, fill="black")
        sheet.save(OUTPUT/f"paired-review-{page}.jpg", quality=92)
    receipt = dict(archive=target.name, archive_sha256=file_sha(target), bytes=target.stat().st_size,
        counts=counts, rows=len(rows), recipe_sha256=file_sha(Path(__file__)), photo_counts=prep["photo_counts"],
        exclusions=prep["exclusions"], development=prep["development"], attribution=prep["attribution"],
        roi_method=prep["primary_review"], validation_units="One hold per named teacher × five target labels; classify controls separately.")
    (EVIDENCE/"inputs.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps({k:receipt[k] for k in ("archive","archive_sha256","bytes","rows","photo_counts")}), flush=True)


if __name__ == "__main__":
    main()
