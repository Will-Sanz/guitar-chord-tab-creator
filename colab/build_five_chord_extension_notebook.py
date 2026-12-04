"""Build the extended five-chord notebook with reproducible source and verified input."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(digest, archive_bytes, destination, matched=False, views=False):
    cells = []
    title = "Matching the camera for similar chord shapes" if matched else "More examples for the same five chords"
    media_name = "five-chord-matched-inputs.zip" if matched else "five-chord-expanded-inputs.zip"
    run_dir = "five-chord-matched-runs" if matched else "five-chord-expanded-runs"
    runner = "five_chord_shapes" if matched else "five_chord_extension"
    sources = ["five_chord_study", "five_chord_extension", "recover_five_export"]
    if matched:
        sources.append(runner)

    def cell(kind, name, content):
        item = dict(cell_type=kind, id=name, metadata={}, source=content.splitlines(keepends=True))
        if kind == "code":
            item.update(outputs=[], execution_count=None)
        cells.append(item)

    overview = ("We compare E, E minor and A minor in matched views of the same guitar and hand. Both recipes "
                "train the same MobileNetV2 with the same loss, class counts, images and augmentation. The "
                "experiment changes only whether a triplet comes from the same camera."
                if matched else "Our first five-chord model recognized two more test holds than the website "
                "but gave a named chord to five of nine unsupported shapes. We added more training examples "
                "and compared lighting, named negative examples and mirror augmentation.")
    if views:
        title = "Keeping fingertip detail during training"
        media_name, run_dir = "five-chord-matched-inputs.zip", "five-chord-paired-views-runs"
        runner = "five_chord_views"
        sources.append(runner)
        overview = ("We compare fitting on wide fretboard crops with fitting on matched wide and tight hand crops. "
                    "The same MobileNetV2 sees the same examples and augmentation schedule in both runs. "
                    "Both models use one wide crop at prediction time.")
    cell("markdown", "intro", f"""# {title}

Penn CIS 5810 · Group 26. {overview}

Select a Google-hosted T4 runtime. Upload `{media_name}` to Colab's Files pane, then choose **Run all**. The final cell keeps a downloadable export inside this private notebook. The inputs cover training and development only, and the independent results are scored afterward.""")
    cell("code", "setup", f"""from pathlib import Path
import hashlib, importlib.util, json, subprocess, sys, time
import torch

if not torch.cuda.is_available():
    raise RuntimeError("In Runtime, connect to a Google-hosted T4 GPU.")
data = Path("/content/{media_name}")
expected_size = {archive_bytes}
for _ in range(60):
    if data.is_file() and data.stat().st_size == expected_size:
        break
    time.sleep(2)
if not data.is_file() or data.stat().st_size != expected_size:
    raise OSError("The reviewed archive upload has not finished. Wait for the Files upload.")
with data.open("rb") as input_file:
    received = hashlib.file_digest(input_file, "sha256").hexdigest()
assert received == {digest!r}
out = Path("/content/{run_dir}")
packages = [package for name, package in (("onnx","onnx==1.19.1"),("onnxruntime","onnxruntime==1.23.2"))
            if importlib.util.find_spec(name) is None]
if packages:
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *packages], check=True)
print("GPU", torch.cuda.get_device_name(0), "· data SHA-256", received)
""")
    for name in sources:
        source = (HERE / f"{name}.py").read_text()
        cell("code", name, f"%%writefile /content/{name}.py\n{source}")
    recovery_args = ', "--views"' if views else ""
    cell("code", "train", f"""command = [sys.executable, "-u", "/content/{runner}.py",
           "--data", str(data), "--output", str(out)]
with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as run:
    for line in run.stdout:
        print(line, end="")
    exit_code = run.wait()
if exit_code:
    if not (out/"selection.json").is_file() or not (out/"five-chords.partial.onnx").is_file():
        raise RuntimeError("The Colab trainer did not finish.")
    subprocess.run([sys.executable, "/content/recover_five_export.py",
                    "--data", str(data), "--output", str(out){recovery_args}], check=True)
""")
    export_cell = """import base64, io, zipfile
from IPython.display import HTML, display

selection = json.loads((out / "selection.json").read_text())
meta = json.loads((out / "model.json").read_text())
for result in selection["comparison"]:
    print(f"{result['name']}: {result['correct']}/{result['total']} target holds; "
          f"{result['other_false_accepts']}/{result['other_total']} unsupported labeled")
print("Selected", selection["selected"], "at epoch", selection["epoch"])
print("ONNX parity", meta["validation_hold_decisions_matched"], "holds")
print("ONNX SHA-256", meta["onnx_sha256"])

artifacts = [out / name for name in ("protocol.json", "selection.json", "model.json", "onnx-validation.json", meta["file"])]
for folder in sorted(p for p in out.iterdir() if p.is_dir()):
    artifacts.extend(folder / name for name in ("curve.json", "result.json"))
archive = io.BytesIO()
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
    for item in artifacts:
        bundle.write(item, item.relative_to(out).as_posix())
payload = archive.getvalue()
assert zipfile.ZipFile(io.BytesIO(payload)).testzip() is None
print("FRET-EXPANDED-RUN", len(payload), hashlib.sha256(payload).hexdigest())
encoded = base64.b64encode(payload).decode("ascii")
display(HTML('<a download="fret-expanded-colab.zip" href="data:application/zip;base64,' + encoded + '">Download the completed model and training receipts</a>'))
"""
    if views:
        export_cell = export_cell.replace("FRET-EXPANDED-RUN", "FRET-VIEWS-RUN").replace(
            "fret-expanded-colab.zip", "fret-paired-views-colab.zip")
    cell("code", "save", export_cell)
    metadata = dict(accelerator="GPU", colab=dict(name=destination.name, gpuType="T4"),
                    kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python"))
    notebook = dict(nbformat=4, nbformat_minor=5, metadata=metadata, cells=cells)
    destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_sha256")
    parser.add_argument("archive_bytes", type=int)
    parser.add_argument("--output", type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--matched", action="store_true")
    variant.add_argument("--views", action="store_true")
    settings = parser.parse_args()
    if len(settings.data_sha256) != 64 or any(c not in "0123456789abcdef" for c in settings.data_sha256):
        parser.error("Use the SHA-256 of the reviewed training archive.")
    if settings.archive_bytes <= 0:
        parser.error("Provide the reviewed archive's positive byte count.")
    default = "Fret_Matched_Camera_Training.ipynb" if settings.matched else "Fret_Expanded_Training.ipynb"
    if settings.views:
        default = "Fret_Paired_Crop_Training.ipynb"
    build(settings.data_sha256, settings.archive_bytes, settings.output or HERE / default, settings.matched, settings.views)
