"""Build the hosted training notebook with its pinned input checks and complete model code."""
import json
from pathlib import Path

base = Path(__file__).resolve().parents[1]
manifest = json.loads((base/"results/award_training_2026_12_03/inputs.json").read_text())
evaluation = json.loads((base/"results/award_training_2026_12_03/evaluation_inputs.json").read_text())
registered = json.loads((base/"results/award_training_2026_12_03/preregistration.json").read_text())
code = (base/"colab/ten_chord_study.py").read_text()
cells = []

def add(kind, cell_id, content):
    v=dict(cell_type=kind,id=cell_id,metadata={},source=content.splitlines(True))
    if kind=="code":
        v.update(outputs=[],execution_count=None)
    cells.append(v)

add("markdown","outline","""# Can Fret learn a tenth chord?

**Penn CIS 5810 · Group 26.** We add B minor and start MobileNetV2 from the guitar weights that power our website. Two recipes compare project training data with the same recipe plus published, fretboard-focused photographs.

Choose **Runtime → Run all** using a hosted T4 GPU. The first cell uses the project files in your Penn Drive. You can also upload the team’s single **fret-ten-colab-inputs.zip** directly into the runtime using its Files pane before starting. This mode needs no Drive mount and offers a ZIP download at the end. Both fits save their checkpoints, epoch histories and per-hold validation calls under **fret-ten-runs**.

The development set has 21 chord holds. After selection is saved, the last cell opens a separate, checksummed 60-hold evaluation archive. It scores the frozen candidate and website control together and saves their complete predictions. The training package contains no test examples.""")
add("code","inputs",'''from pathlib import Path
import hashlib, json, shutil, zipfile
from google.colab import drive
import torch

if not torch.cuda.is_available():
    raise RuntimeError("Choose Runtime → Change runtime type → T4 GPU, then Run all.")
bundle = Path("/content/fret-ten-colab-inputs.zip")
if bundle.is_file():
    course = Path("/content/fret-course-files")
    course.mkdir(exist_ok=True)
    allowed = {""" + ", ".join(repr(x) for x in [p["name"] for p in manifest["parts"]] +
                              [data["name"] for data in evaluation.values()]) + """}
    with zipfile.ZipFile(bundle) as group:
        if set(group.namelist()) != allowed:
            raise ValueError("Unexpected files in the team's upload")
        group.extractall(course)
else:
    mount = Path("/content/drive")
    if not (mount / "MyDrive").is_dir():
        drive.mount(str(mount))
    course = mount / "MyDrive" / "CIS 581 Fret – Colab training"
if not course.is_dir():
    raise FileNotFoundError("Open this notebook with the Penn account that owns the course folder.")
work = Path("/content/fret-ten-inputs")
work.mkdir(exist_ok=True)
expected = '''+repr(manifest["archive_sha256"])+'''
parts = '''+repr(manifest["parts"])+'''
archive = Path("/content/fret-ten-training.zip")
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
if not archive.exists() or sha(archive) != expected:
    temp = archive.with_suffix(".partial")
    with temp.open("wb") as out:
        for part in parts:
            source = course / part["name"]
            if source.stat().st_size != part["bytes"] or sha(source) != part["sha256"]:
                raise ValueError("Input verification failed for "+part["name"])
            with source.open("rb") as incoming:
                shutil.copyfileobj(incoming, out)
    if sha(temp) != expected:
        raise ValueError("Combined archive failed verification")
    temp.replace(archive)
with zipfile.ZipFile(archive) as z:
    for name in z.namelist():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Unexpected archive name")
    z.extractall(work)
print("Hosted accelerator",torch.cuda.get_device_name(0))
print("Verified dataset", expected)
''')
add("markdown","model-note","""## Model and training recipe

The original eight chord outputs and unknown output initialize the corresponding new head rows. F and B minor learn new rows. The frozen eight-chord teacher supplies a soft target on previously supported chords. The student uses one MobileNetV2 backbone at inference.""")
add("code","training-source","%%writefile /content/ten_chord_study.py\n"+code)
add("markdown","experiments","""## Two controlled runs

Both fits use seed 581, 18 epochs and the same player- and chord-balanced sampler. The second fit also uses the published five-chord training crops and training-split B-minor photographs. We select by average recall across ten development chord classes, with hold-level negative log likelihood as the tiebreaker.""")
add("code","fit","""import sys
sys.path.insert(0,"/content")
source = Path("/content/ten_chord_study.py")
if sha(source) != """+repr(registered["code_sha256"])+""":
    source.write_bytes(source.read_bytes().rstrip(b"\\n") + b"\\n")
if sha(source) != """+repr(registered["code_sha256"])+""":
    raise ValueError("Training code differs from the registered experiment.")
import ten_chord_study as study
results = course / "fret-ten-runs"
selection = study.run(work, results, expected)
for name in study.RECIPES:
    r = json.loads((results/(name+".json")).read_text())
    print(name, r["validation"]["correct"], "/", r["validation"]["total"], "holds at epoch", r["epoch"])
print("Frozen candidate",selection["selected"],selection["weights_sha256"])
""")
add("markdown","score-note","""## Independent test · 60 chord holds

This step runs after both Colab fits have finished. Each guitarist forms each of ten chords twice. We report both 54 original-vocabulary holds and all 60 holds including B minor. A score of 45/60 reaches 75%. To qualify for the website, the candidate must also match or exceed the control on the original nine and preserve its PyTorch decisions in the browser export. The score files and any qualifying export are saved in **fret-ten-runs/full-test**.""")
add("code","full-test","""import importlib.util, subprocess
if not (results/"selection.json").is_file():
    raise RuntimeError("Finish the two training runs and freeze their selection first.")
packs = """ + repr(evaluation) + """
final = Path("/content/fret-frozen-evaluation")
final.mkdir(parents=True, exist_ok=True)
for item in packs.values():
    if sha(course / item["name"]) != item["sha256"]:
        raise ValueError("Unexpected evaluation archive: " + item["name"])
with zipfile.ZipFile(course / packs["support"]["name"]) as support:
    if any(Path(n).is_absolute() or ".." in Path(n).parts for n in support.namelist()):
        raise ValueError("Unexpected evaluation support filename")
    support.extractall(final)
with zipfile.ZipFile(course / packs["evaluation"]["name"]) as heldout:
    destinations = {"fields.npy":"scratch/award_test/frozen", "rows.json":"scratch/award_test/frozen",
                    "manifest.json":"results/award_test_2026_12_03", "freeze.json":"results/award_test_2026_12_03"}
    if set(heldout.namelist()) != set(destinations):
        raise ValueError("Unexpected evaluation file list")
    for name, parent in destinations.items():
        target = final/parent/name
        target.parent.mkdir(parents=True,exist_ok=True)
        with heldout.open(name) as src, target.open("wb") as dst:
            shutil.copyfileobj(src,dst)
missing = [pkg for module,pkg in [("onnx","onnx==1.19.1"),("onnxruntime","onnxruntime==1.23.2")]
           if importlib.util.find_spec(module) is None]
if missing:
    subprocess.run([sys.executable,"-m","pip","install","--quiet",*missing],check=True)
destination = results/"full-test"
subprocess.run([sys.executable,str(final/"colab/score_frozen_test.py"),
                "--selected-dir",str(results),"--output-dir",str(destination)],check=True)
decision = json.loads((destination/"release-decision.json").read_bytes())
print("Candidate:",decision["full_correct"],"/ 60 on all ten chords")
print("Website control:",decision["control_full_correct"],"/ 60 on the same holds")
print("Original nine:",decision["core_correct"],"/ 54 candidate and",decision["control_core_correct"],"/ 54 control")
print("Qualifies for website:",decision["eligible_for_browser_release"])
if bundle.is_file():
    from google.colab import files
    archive_path = shutil.make_archive("/content/fret-ten-colab-results","zip",root_dir=results)
    files.download(archive_path)
""")
add("markdown","sources","""## Sources and interpretation

The training expansion includes the training partition of the published five-chord study, the project’s original annotated Nikon and video examples, and published B minor photographs. The anonymous photographs have no complete performer ledger. Their file counts describe training images, not independent people. Fresh test clips and published validation/test directories were excluded from fitting.

[Anand, Menta and Cortez training dataset](https://www.kaggle.com/datasets/jasraj312/guitar-chords-fretboard-crop-dataset-5-classes) · [dduka guitar-chords](https://huggingface.co/datasets/dduka/guitar-chords) · [Albert annotation source](https://github.com/LincLabUCCS/Albert) · [Earlier six Colab runs](https://colab.research.google.com/drive/17OUYlINu-ipzFdKPW9vPh4FjIqCKGA5z)""")
study_dir = base / 'results/award_training_2026_12_03'
result_path = base / 'results/award_test_2026_12_03/release-decision.json'
if result_path.is_file():
    result = json.loads(result_path.read_text())
    fits = [json.loads((study_dir/(name+'.json')).read_text())
            for name in ('guitar-warm-start','published-fretboards')]
    selected = json.loads((study_dir/'selection.json').read_text())
    lines = ['## Measured results', '', f"Both 18-epoch runs finished on a Google Colab {selected['hardware']['accelerator']}.", '',
             '| Training recipe | Development holds | Selected epoch |', '| --- | --- | --- |']
    for fit in fits:
        lines.append(f"| {fit['recipe']} | {fit['validation']['correct']} / {fit['validation']['total']} | {fit['epoch']} |")
    lines.extend(['',f"The selected recipe recognized **{result['full_correct']}/{result['full_total']}** holds; the website recognized **{result['control_full_correct']}/{result['full_total']}**. "+
                  f"Across the original nine chords the counts were {result['core_correct']}/{result['core_total']} and {result['control_core_correct']}/{result['core_total']}. The target was 45/60.", '',
                  'The recorded scores come from the archived per-hold predictions. The cells below can reproduce the experiment.'])
    add('markdown','measured','\n'.join(lines))
    cells.insert(1, cells.pop())
    archived = study_dir/'colab-execution.json'
    if archived.is_file():
        logs = json.loads(archived.read_text())['cells']
        for cell in cells:
            if cell['id'] in logs:
                log = logs[cell['id']]
                cell['execution_count'] = log['execution_count']
                cell['outputs'] = [{'output_type':'stream','name':'stdout','text':log['text']}]
notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(accelerator="GPU",
              colab=dict(name="Fret_Ten_Chord_Training.ipynb",gpuType="T4"),
              kernelspec=dict(name="python3",display_name="Python 3"),
              language_info=dict(name="python")),cells=cells)
(base/"colab/Fret_Ten_Chord_Training.ipynb").write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+"\n")
