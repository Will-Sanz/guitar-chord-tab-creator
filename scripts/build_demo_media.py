"""Prepare the five audience recordings and their saved visual predictions."""

import ast
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "recorded_strums" / "clips"
OUT = ROOT / "web" / "demo-media"
STUDY = ROOT / "results" / "final_colab_2026_12_03"
FINGERINGS = {"G": "3 2 0 0 0 3", "C": "x 3 2 0 1 0", "D": "x x 0 2 3 2",
              "Em": "0 2 2 0 0 0", "Am": "x 0 2 2 1 0"}
POSTER_TIMES = [0.84, 0.84, 0.84, 0.84, 0.84]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def recorded_predictions():
    """Read only the data literal in the portable, self-contained Colab replay."""
    book = json.loads((ROOT / "colab" / "Fret_Demo_Day.ipynb").read_text())
    cell = next(c for c in book["cells"] if c.get("id") == "load-samples")
    tree = ast.parse("".join(cell["source"]))
    payload = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                   and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "payload")
    return json.loads(gzip.decompress(base64.b64decode(ast.literal_eval(payload))))


def ffmpeg(arguments):
    return subprocess.check_output(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                                    "-y", *map(str, arguments)])


def read_frame(path, t):
    raw = ffmpeg(["-ss", t, "-i", path, "-map", "0:v:0", "-frames:v", 1,
                  "-f", "image2pipe", "-vcodec", "png", "-"])
    with Image.open(io.BytesIO(raw)) as frame:
        return frame.convert("RGB")


def timestamp(seconds):
    millis = int(round(seconds * 1000))
    return f"00:{millis // 60000:02d}:{millis // 1000 % 60:02d}.{millis % 1000:03d}"


def studio_e_recording():
    license_record = ROOT / "results/nine_goal_2026_11_11/licensed_expanded_sources.json"
    record = json.loads(license_record.read_text())["andy7"]
    if not record["license"].startswith("Creative Commons Attribution") or ["E", 88] not in record["holds"]:
        raise ValueError("The source receipt must identify both the license and the E-major hold.")
    source = ROOT / "scratch/nine_goal_20261111/andy7.mp4"
    audio = source.with_name("andy7_audio.m4a")
    movie, poster, captions = (OUT / ("studio-e." + extension) for extension in ("mp4", "jpg", "vtt"))
    # The shipped excerpt is enough to rebuild the website without the full lesson.
    if source.is_file() and audio.is_file():
        if sha256(source) != record["video_sha256"]:
            raise ValueError("The lesson differs from the credited source.")
        ffmpeg(["-ss", 88, "-i", source, "-ss", 88, "-i", audio, "-t", 2,
                "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", -1,
                "-vf", "crop=752:424:522:35,scale=960:540,setsar=1,format=yuv420p",
                "-c:v", "libx264", "-crf", 19, "-preset", "medium",
                "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", movie])
    if not movie.is_file():
        raise FileNotFoundError("Restore the shipped studio-e.mp4 or supply the credited lesson.")
    read_frame(movie, .7).save(poster, quality=91, optimize=True, progressive=True)
    captions.write_text("WEBVTT\n\n00:00:00.000 --> 00:00:02.000\n[Andy Guitar demonstrates E major.]\n")
    return {
        "id": "studio-e", "title": "E major · Andy Guitar", "truth": "E", "durationSec": 2.0,
        "video": "/demo-media/studio-e.mp4", "poster": "/demo-media/studio-e.jpg",
        "captions": "/demo-media/studio-e.vtt", "fingering": "0 2 2 1 0 0",
        "roi": [.225, .12, .985, .995], "sourceStartSeconds": 88, "sourceEndSeconds": 90,
        "description": "Close-up of an E-major shape with the original sound. The dots beside the recording show standard fingering.",
        "credit": f"Teaching clip from our training footage. {record['title']} by {record['creator']}. Cropped with original sound (1:28–1:30). Creative Commons Attribution.",
        "sources": [{"label": "Original video", "url": record["url"] + "&t=88s"},
                    {"label": "License information", "url": "https://support.google.com/youtube/answer/2797468?hl=en"}],
        "purpose": "Teaching example from a training source. Excluded from evaluation.",
        "sourceSha256": record["video_sha256"], "mediaSha256": sha256(movie)
    }


def main():
    samples = recorded_predictions()
    source_records = {(item["chord"], int(item["strum"])): item
                      for item in json.loads((SOURCE / "manifest.json").read_text())}
    production = json.loads((STUDY / "input_manifest.json").read_text())["deployed_onnx_sha256"]
    candidate = json.loads((STUDY / "verification.json").read_text())["checkpoint_sha256"]
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": 1,
        "sampleRateHz": 5,
        "purpose": "Five audience examples supplied and recorded by the project team. These development recordings do not contribute to test scores.",
        "recordingCredit": "CIS 5810 Group 26 · original team recordings",
        "model": {
            "website": {"name": "Retained MobileNetV2 with F routing", "sha256": production},
            "candidate": {"name": "Colab staged MobileNetV2, seed 581", "sha256": candidate},
            "roi": [0.45, 0.20, 0.92, 0.85],
            "aggregation": "Time-average the original-frame class probabilities, then apply the 0.40 threshold."
        },
        "clips": [],
        "studioClips": [studio_e_recording()],
        "hero": "/demo-media/hero.jpg",
        "contactSheet": "/demo-media/contact-sheet.jpg"
    }
    tiles = []
    for sample, poster_time in zip(samples, POSTER_TIMES, strict=True):
        number, chord = sample["sample"], sample["truth"]
        key = f"take-{number:02d}"
        record = source_records[chord, 1]
        source = SOURCE / record["file"]
        if sha256(source) != sample["clip_sha256"] or record["sha256"] != sample["clip_sha256"]:
            raise ValueError(f"{key} does not match the source scored in the training notebook")
        clip = OUT / f"{key}.mp4"
        ffmpeg(["-i", source, "-map", "0:v:0", "-map", "0:a:0", "-map_metadata", -1,
                "-vf", "scale=960:-2:out_color_matrix=bt709:out_transfer=bt709:out_primaries=bt709,format=yuv420p",
                "-c:v", "libx264", "-crf", 19, "-preset", "medium",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", clip])
        duration = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
                         "format=duration", "-of", "default=nw=1:nk=1", str(clip)]))
        poster = read_frame(clip, poster_time)
        poster.save(OUT / f"{key}.jpg", quality=90, optimize=True, progressive=True)
        if number == 5:
            original = read_frame(source, poster_time)
            width, height = original.size
            box = (round(width * 0.255), round(height * 0.245),
                   round(width * 0.895), round(height * 0.885))
            hero = ImageOps.fit(original.crop(box), (1200, 675), method=Image.Resampling.LANCZOS)
            hero = ImageEnhance.Contrast(hero).enhance(1.08)
            hero.save(OUT / "hero.jpg", quality=92, optimize=True, progressive=True)
        caption = f"WEBVTT\n\n00:00:00.000 --> {timestamp(duration)}\n[An acoustic guitar strums once and rings out.]\n"
        (OUT / f"{key}.vtt").write_text(caption)
        frames = [{"time": t, "website": w, "candidate": c} for t, w, c in
                  zip(sample["times"], sample["website"], sample["candidate"], strict=True)]
        manifest["clips"].append({
            "id": key, "title": f"Take {number:02d}", "video": f"/demo-media/{key}.mp4",
            "poster": f"/demo-media/{key}.jpg", "captions": f"/demo-media/{key}.vtt",
            "durationSec": round(duration, 3), "truth": chord, "websiteHold": sample["website_hold"],
            "candidateHold": sample["candidate_hold"], "fingering": FINGERINGS[chord], "frames": frames,
            "description": "A guitarist holds a shape near the headstock of a black acoustic guitar and plays a single strum.",
            "sourceSha256": sample["clip_sha256"], "mediaSha256": sha256(clip)
        })
        tiles.append((key, poster))
    sheet = Image.new("RGB", (1600, 236), "#191a17")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=20)
    for i, (key, poster) in enumerate(tiles):
        x = i * 320
        thumb = ImageOps.fit(poster, (304, 174))
        sheet.paste(thumb, (x + 8, 8))
        draw.text((x + 10, 196), key.replace("-", " ").upper(), fill="#f7f2e7", font=font)
    sheet.save(OUT / "contact-sheet.jpg", quality=87, optimize=True, progressive=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
