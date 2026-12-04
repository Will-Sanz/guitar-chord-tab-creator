"""Package the runnable demo and the class deliverables from the repository root."""
from pathlib import Path
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables"
CODE = OUT / "Group26_Project_Code.zip"
COURSE = OUT / "Group26_Final_Submission.zip"
MATERIALS = ("README.md", "Group26_Final_Project_Report.pdf", "Group26_Demo_Slides.pdf", "Group26_Demo_Slides.pptx",
             "Demo_speaking_guide.md", "Fret_Demo_Backup.mp4", "Fret_Demo_Captions.vtt",
             "Fret_Demo_Transcript.txt", CODE.name)


def add(archive, name, data):
    entry = zipfile.ZipInfo(name, date_time=(2026, 12, 3, 0, 0, 0))
    entry.external_attr = 0o644 << 16
    archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=5)


def code_files():
    files = set(ROOT.glob("*.py"))
    for name in ["web", "colab", "tests", "scripts", "dist", "results/award_training_2026_12_03",
                 "results/award_test_2026_12_03", "results/final_colab_2026_12_03",
                 "results/award_confirmation_2026_12_03", "results/award_followup_2026_12_03",
                 "results/five_chord_2026_12_04", "results/five_confirmation_2026_12_04",
                 "results/five_expanded_2026_12_04", "results/five_confirmation_more_2026_12_04",
                 "results/five_shapes_2026_12_04", "results/five_confirmation_shapes_2026_12_04",
                 "results/five_shape_pairs_2026_12_04", "results/five_views_2026_12_04",
                 "results/five_confirmation_views_2026_12_04", "results/five_diversity_2026_12_04"]:
        files.update(f for f in (ROOT/name).rglob("*") if f.is_file() and "__pycache__" not in f.parts
                     and f.name != ".DS_Store" and f.suffix != ".pyc")
    for f in ["package.json", "package-lock.json", "vercel.json", "requirements.txt", "requirements-web.txt",
              "data/SOURCES.md", "results/balanced_nine_2026_11_11/README.md",
              "results/balanced_nine_2026_11_11/final_results.json", "results/ta_edges_2026_11_11/README.md",
              "results/eight_chord_teachers_2026_11_09/finetuned.pt", "report/RESEARCH_LOG.md",
              "deliverables/build_slides.mjs", "deliverables/build_report.py",
              "deliverables/assets/g-major-demo-reveal.png", "deliverables/assets/live-studio.png"]:
        files.add(ROOT/f)
    return sorted(files)


def main():
    model = json.loads((ROOT/"web/model.json").read_bytes())
    if (ROOT/"web"/model["file"]).read_bytes() != (ROOT/"dist"/model["file"]).read_bytes():
        raise ValueError("Run npm run build before packaging")
    guide = (OUT/"README.md").read_text()
    code_guide = ("# Group 26 · Fret Lab project code\n\n"
                  "The compiled site in `dist/` runs offline. Its source is in `web/`. "
                  "The final training and evaluation code is in `colab/` and the receipts are in `results/`. "
                  "The outer submission archive contains the report, slides, video and presenter guide.\n\n"
                  + guide[guide.index("## Run the site offline"):])
    temp = CODE.with_suffix(".partial")
    with zipfile.ZipFile(temp,"w") as archive:
        add(archive, "README.md", code_guide.encode())
        for path in code_files():
            add(archive, path.relative_to(ROOT).as_posix(), path.read_bytes())
    temp.replace(CODE)
    temp = COURSE.with_suffix(".partial")
    with zipfile.ZipFile(temp,"w") as archive:
        for name in MATERIALS:
            add(archive, name, (OUT/name).read_bytes())
    temp.replace(COURSE)
    for path in [CODE,COURSE]:
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError("Corrupt file: " + bad)
            print(path.name, path.stat().st_size, "bytes,", len(archive.namelist()), "entries")


if __name__ == "__main__":
    main()
