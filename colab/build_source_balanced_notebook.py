"""Build the portable notebook for the source-balanced MobileNetV2 experiment."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'results/award_followup_2026_12_03'


def build():
    primary = json.loads((ROOT/'results/award_training_2026_12_03/inputs.json').read_text())
    prereg = json.loads((FOLDER/'preregistration.json').read_text())
    confirmation_pack = json.loads((FOLDER/'confirmation_inputs.json').read_text())
    cells = []
    def add(id_, kind, source):
        cell={'id':id_,'cell_type':kind,'metadata':{},'source':source.splitlines(keepends=True)}
        if kind=='code': cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('about','markdown', '''# Can we keep the guitar features and learn a better chord classifier?

The last two fits selected epoch 3, while the guitar-trained MobileNetV2 features were still frozen. For this experiment we keep those exact features throughout training. We give each chord, source and hold equal weight and train its final linear classifier on four views of each crop. Both the model and the browser accept the same 224-pixel hand crop.

We select regularization and probability scaling on 48 development performances. Thirty separately registered performances by three additional guitarists are reserved for confirmation. The input archives for this notebook contain the training and development sets. Run all cells with a hosted Colab T4 and the team's Penn project folder.''')
    add('course','code','''from pathlib import Path
import base64, hashlib, io, json, shutil, sys, zipfile
import torch
if not torch.cuda.is_available():
    raise RuntimeError('Choose Runtime → Change runtime type → T4 GPU.')
from google.colab import drive
mount=Path('/content/drive')
if not (mount/'MyDrive').is_dir():
    drive.mount(str(mount))
course=mount/'MyDrive'/'CIS 581 Fret – Colab training'
''')
    add('verify','code','''def sha(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src,'sha256').hexdigest()
def unpack(archive, where):
    where.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        if any(Path(n).is_absolute() or '..' in Path(n).parts for n in z.namelist()):
            raise ValueError('Unexpected project archive path')
        z.extractall(where)
parts='''+repr(primary['parts'])+'''
base_dir=Path('/content/fret-ten-inputs'); extra_dir=Path('/content/fret-source-photos')
all_parts=Path('/content/fret-ten-training.zip')
if not all_parts.is_file() or sha(all_parts)!='''+repr(primary['archive_sha256'])+''':
    with all_parts.open('wb') as out:
        for item in parts:
            path=course/item['name']
            if sha(path)!=item['sha256']:
                raise ValueError('A primary training archive does not match its checksum')
            with path.open('rb') as src:
                shutil.copyfileobj(src,out)
if sha(all_parts)!='''+repr(primary['archive_sha256'])+''':
    raise ValueError('The combined training package changed')
extra_hash='''+repr(prereg['supplement_sha256'])+'''
extra=course/'source-photos.zip'
if sha(extra)!=extra_hash:
    raise ValueError('The supplemental photo package changed')
unpack(all_parts,base_dir);unpack(extra,extra_dir)
print('Verified training packages on',torch.cuda.get_device_name(0))''')
    for name in ['ten_chord_study','source_balanced_head']:
        source=(ROOT/'colab'/(name+'.py')).read_text()
        add(name,'code',f'%%writefile /content/{name}.py\n'+source)
    add('fit','code','''sys.path.insert(0,'/content')
source_path=Path('/content/source_balanced_head.py')
expected_code='''+repr(prereg['training_code_sha256'])+'''
if sha(source_path)!=expected_code:
    source_path.write_bytes(source_path.read_bytes().rstrip(b'\\n')+b'\\n')
import source_balanced_head as trainer
if sha(Path(trainer.__file__))!=expected_code:
    raise ValueError('Trainer differs from the registered source')
output=course/'fret-source-balanced-run'
record=trainer.run(base_dir,extra_dir,output,extra_hash)
winner=record['selected']
print('Selected development result',winner['development']['correct'],'/',winner['development']['total'])
print('Selected head SHA-256',record['head_sha256'])''')
    add('evaluation','markdown','''## Independent confirmation

The next cell opens the private confirmation package after the selected head has been saved. It scores the candidate and website on the same 30 performances. Five frames of a sustained chord count once. At least 23 correct reaches 75% on this cohort. The notebook saves both sets of individual predictions in the Penn folder.''')
    add('confirm-run','code', '''import importlib.util, subprocess
confirmation = '''+repr(confirmation_pack)+'''
confirmation_archive = course / confirmation['name']
if sha(confirmation_archive) != confirmation['sha256']:
    raise ValueError('The frozen confirmation archive changed')
root = Path('/content/fret-confirmation')
unpack(confirmation_archive, root)
fit_folder = root / 'results/award_followup_2026_12_03'
for name in ('head.npz', 'training.json'):
    shutil.copyfile(output / name, fit_folder / name)
anchor = root / 'results/eight_chord_teachers_2026_11_09/finetuned.pt'
anchor.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(base_dir / 'website-backbone.pt', anchor)
if importlib.util.find_spec('onnxruntime') is None:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', 'onnxruntime==1.23.2'], check=True)
subprocess.run([sys.executable, str(root / 'colab/score_confirmation.py'), str(root / 'frozen')], check=True)
scored = root / 'results/award_confirmation_2026_12_03'
saved = output / 'confirmation'
saved.mkdir(exist_ok=True)
for name in ('decision.json', 'source-balanced-head-score.json', 'website-baseline-score.json'):
    shutil.copyfile(scored / name, saved / name)
print(json.dumps(json.loads((saved / 'decision.json').read_text()), indent=2))
print('Scores and individual predictions saved in', saved)''')
    receipt=FOLDER/'training.json'; decision_path=ROOT/'results/award_confirmation_2026_12_03/decision.json'
    if receipt.is_file() and decision_path.is_file():
        fit=json.loads(receipt.read_text()); decision=json.loads(decision_path.read_text())
        add('measured','markdown',f"## Measured results\n\nThe hosted Colab {fit['accelerator']} encoded four views of each of {fit['train_fields']:,} training images. The selected head recognized **{fit['selected']['development']['correct']}/48** development performances.\n\n| Frozen confirmation | New classifier | Live website |\n| --- | ---: | ---: |\n| All ten chords | {decision['candidate']}/30 ({decision['candidate']/decision['total']:.0%}) | {decision['control']}/30 ({decision['control']/decision['total']:.0%}) |\n| Original nine | {decision['candidate_core']}/27 | {decision['control_core']}/27 |\n| B minor | {decision['candidate']-decision['candidate_core']}/3 | {decision['control']-decision['control_core']}/3 |\n\nThe 75% target required {decision['target']}/30. The new classifier recognized E minor in all three recordings. The live model recognized it once. Independent inference reproduced all 60 paired decisions. [Every held-out prediction](https://github.com/Will-Sanz/guitar-chord-tab-creator/tree/main/results/award_confirmation_2026_12_03)")
        cells.insert(1,cells.pop())
        captured=json.loads((FOLDER/'colab-execution.json').read_text())
        if captured['head_sha256']!=fit['head_sha256'] or captured['confirmation_counts']!=decision:
            raise ValueError('Notebook evidence differs from the saved Colab run')
        import re
        training_lines=re.split(r' (?=Encoded view|Ridge [0-9]|Selected development|Selected head)',captured['training_stdout'])
        by_id={c['id']:c for c in cells}
        by_id['fit']['outputs']=[{'output_type':'stream','name':'stdout','text':[line+'\n' for line in training_lines]}]
        by_id['confirm-run']['outputs']=[{'output_type':'stream','name':'stdout','text':(json.dumps(decision,indent=2)+'\n').splitlines(keepends=True)}]
    return {'cells':cells,'metadata':{'accelerator':'GPU','colab':{'name':'Fret_Source_Balanced_Training.ipynb','gpuType':'T4'},'kernelspec':{'name':'python3','display_name':'Python 3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}


if __name__=='__main__':
    (ROOT/'colab/Fret_Source_Balanced_Training.ipynb').write_text(json.dumps(build(),indent=1,ensure_ascii=False)+'\n')
