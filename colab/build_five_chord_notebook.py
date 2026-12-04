"""Render the five-chord GPU notebook with the same standalone trainer as the CLI."""
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
script = (here/"five_chord_study.py").read_text()
cells = []


def add(kind, ident, text):
    cell = dict(cell_type=kind, id=ident, metadata={}, source=text.splitlines(keepends=True))
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


add("markdown","intro","""# Can Fret recognize five open guitar chords?

Penn CIS 5810 · Group 26. We keep the guitar-trained MobileNetV2 and recognize C, D, E, E minor and G. A sixth output lets the model reject an unsupported chord. This notebook compares the same performances using two crops and two lighting treatments.

Select a hosted GPU and run all cells. The team’s `five-chord-inputs-reviewed.zip` can be placed in the course folder in Penn Drive or uploaded into Colab’s Files pane. Every experiment saves its progress and weights to Penn Drive. The last cell exports an ONNX model and checks its decisions against the selected PyTorch model. Data in this notebook are training and development only.""")
add("code","setup",'''from pathlib import Path
import hashlib, importlib.util, json, shutil, subprocess, sys
from google.colab import drive
import torch

if not torch.cuda.is_available():
    raise RuntimeError("In Runtime, select a hosted T4 GPU, then reconnect.")
mount = Path("/content/drive")
if not (mount / "MyDrive").is_dir():
    drive.mount(str(mount))
course = mount/"MyDrive"/"CIS 581 Fret – Colab training"
archive = Path("/content/five-chord-inputs-reviewed.zip")
if not archive.is_file():
    source = course/archive.name
    if not source.is_file():
        raise FileNotFoundError("Upload five-chord-inputs-reviewed.zip to Colab Files or the Penn course folder.")
    shutil.copyfile(source, archive)
with archive.open("rb") as source:
    actual_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
if actual_sha256 != "e739cac8a5f7b56517202922d5f25f6e52cda93d3da08e455f26d9e5026e5c1f":
    raise ValueError("Training inputs differ from the reviewed archive.")
output = course/"five-chord-runs"
output.mkdir(parents=True,exist_ok=True)
requirements = [pkg for mod,pkg in (("onnx","onnx==1.19.1"),("onnxruntime","onnxruntime==1.23.2"))
                if importlib.util.find_spec(mod) is None]
if requirements:
    subprocess.run([sys.executable,"-m","pip","install","--quiet",*requirements],check=True)
print("Hosted GPU",torch.cuda.get_device_name(0))
print("Persistent results",output)
''')
add("markdown","recipe","""## Compare four training conditions

The hand crop follows the fingers. The fretboard crop includes their position along the neck. For each crop, one fit uses ImageNet normalization and one subtracts the mean of that individual RGB image. All four use the same five-chord examples, unsupported-chord examples, warm-start weights, seed, training draws, selection rule and fixed 0.40 abstention threshold. Each uses the published rotation, translation and color jitter during training.

Each independently formed validation hold receives one vote. Unknown counts as a miss on the five named chords. False accepts on unsupported holds are reported separately. The reported 88.07% external result used C, D, Em, F and G on 218 photos. Our E chord, held video performances and MobileNetV2 differ. [Primary study](https://hackmd.io/1B1YNwtLSUOeyzHfWY8yQw)""")
add("code","source","%%writefile /content/five_chord_study.py\n"+script)
add("code","train",'''import hashlib
trainer = Path("/content/five_chord_study.py")
trainer.write_bytes(trainer.read_bytes().rstrip(b"\\n") + b"\\n")
if hashlib.sha256(trainer.read_bytes()).hexdigest() != '''+repr(hashlib.sha256(script.encode()).hexdigest())+''':
    raise ValueError("The training source differs from the notebook build.")
subprocess.run(
    [sys.executable, "-u", "/content/five_chord_study.py", "--data", str(archive), "--output", str(output)],
    check=True)
''')
add("markdown","interpret","""## Read the development evidence

Selection uses the highest mean recall of the five chords, with average hold-level negative log likelihood breaking ties. The winner’s graph accepts the website’s existing normalized RGB tensor and returns logits and probabilities. Its JSON manifest names the required crop, verified checkpoint and ONNX hashes. A fresh, separately frozen test must evaluate this candidate before any website release.""")
add("code","summary",'''selection = json.loads((output/"selection.json").read_text())
for row in selection["comparison"]:
    print(f"{row['name']:21s} {row['correct']}/{row['total']} known holds, "
          f"{row['other_false_accepts']}/{row['other_total']} unsupported holds named as supported")
meta = json.loads((output/"model.json").read_text())
print("Selected",selection["selected"],"at epoch",selection["epoch"])
print("Independent validation calls matched by ONNX",meta["validation_hold_decisions_matched"])
print("Model",meta["file"],meta["onnx_sha256"])
''')
doc = dict(nbformat=4,nbformat_minor=5,metadata=dict(accelerator="GPU",
           colab=dict(name="Fret_Five_Chord_Study.ipynb",gpuType="T4"),
           kernelspec=dict(name="python3",display_name="Python 3"),language_info=dict(name="python")),cells=cells)
(here/"Fret_Five_Chord_Study.ipynb").write_text(json.dumps(doc,indent=1,ensure_ascii=False)+"\n")
