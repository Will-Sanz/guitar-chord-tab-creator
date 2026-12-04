"""Build the course submission and offline source archives from a Git checkout."""

import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables"
CODE = OUT / "Group26_Project_Code.zip"
COURSE = OUT / "Group26_Final_Submission.zip"

MATERIALS = (
    "README.md", "Group26_Final_Project_Report.pdf", "Group26_Demo_Slides.pdf",
    "Group26_Demo_Slides.pptx", "Demo_speaking_guide.md", "Fret_Demo_Backup.mp4",
    "Fret_Demo_Captions.vtt", "Fret_Demo_Transcript.txt",
    "demo-media/Fret_Performance.mp4", "demo-media/Fret_Upload_and_Edit.mp4",
    "demo-media/Fret_E_to_Em.mp4", "demo-media/Fret_Audience_Challenge.mp4",
)
ARCHIVED_FEATURES = "results/ta_edges_2026_11_11/nine/model7_features.npz"
REPORT_SOURCE = {
    "deliverables/build_report.py", "deliverables/final_demo_story.json",
    "deliverables/assets/live-studio.png",
}
GUIDE = f"""# Fret Lab project code

The compiled site, browser model and demo clips are in `dist/`. The app source
is in `web/`, training and evaluation code is in `colab/`, and scores and
protocols are in `results/`. The outer archive contains the report and demo.

Run the site offline with Python 3.

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory dist
```

Open http://127.0.0.1:8000. To try upload and export, select
`web/demo-media/take-05.mp4`, choose **Right half**, and click **Create tabs**.

For a fresh build, first restore the model and performance clip to the source
folder. The archive includes one copy of each. Then run these commands with Node 22.

```sh
cp dist/nine-chords-f-route.onnx web/
cp dist/demo-media/performance.mp4 web/demo-media/
npm ci
npm test
npm run build
```

The archival Python recount also needs the [original F-route feature bundle](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/3a5bea50b4ae806ae2409df993981cf4aafadc06/{ARCHIVED_FEATURES}).
Save it in `{ARCHIVED_FEATURES}` before running the recount.
"""


def tracked_sources(duplicates):
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    for name in raw.decode().split("\0"):
        if not name or name in {"README.md", ARCHIVED_FEATURES} or name in duplicates:
            continue
        if name.startswith("deliverables/") and name not in REPORT_SOURCE:
            continue
        yield name, ROOT / name


def write_zip(target, files, guide=None):
    temp = target.with_suffix(".partial")
    try:
        with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
            if guide:
                archive.writestr("README.md", guide)
            for name, path in files:
                archive.write(path, name)
        with zipfile.ZipFile(temp) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f"Corrupt archive entry: {bad}")
            count = len(archive.infolist())
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{target.name}: {target.stat().st_size:,} bytes, {count} entries")


def main():
    model = json.loads((ROOT / "web/model.json").read_bytes())
    shared = [model["file"], "demo-media/performance.mp4"]
    for name in shared:
        source, built = ROOT / "web" / name, ROOT / "dist" / name
        if not built.is_file() or source.read_bytes() != built.read_bytes():
            raise ValueError(f"Run npm run build before packaging: {name}")
    files = list(tracked_sources({f"web/{name}" for name in shared}))
    files.extend((p.relative_to(ROOT).as_posix(), p) for p in sorted((ROOT / "dist").rglob("*"))
                 if p.is_file())
    write_zip(CODE, files, guide=GUIDE)
    write_zip(COURSE, ((name, OUT / name) for name in (*MATERIALS, CODE.name)))


if __name__ == "__main__":
    main()
