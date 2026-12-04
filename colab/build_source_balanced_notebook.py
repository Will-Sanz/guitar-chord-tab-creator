"""Build the portable notebook for the source-balanced MobileNetV2 experiment."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'results/award_followup_2026_12_03'


def build():
    primary = json.loads((ROOT/'results/award_training_2026_12_03/inputs.json').read_text())
    prereg = json.loads((FOLDER/'preregistration.json').read_text())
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

The scorer joins the selected head to the original guitar-trained MobileNetV2, verifies every held-out image, and compares the candidate and website on exactly the same 30 performances. Five images of each performance produce one vote. At least 23 correct reaches the 75% target on this cohort. The score receipts and per-performer results are in the project repository.''')
    receipt=FOLDER/'training.json'; decision_path=ROOT/'results/award_confirmation_2026_12_03/decision.json'
    if receipt.is_file() and decision_path.is_file():
        fit=json.loads(receipt.read_text()); decision=json.loads(decision_path.read_text())
        add('measured','markdown',f"## Measured results\n\nOn a Google Colab {fit['accelerator']}, the selected head recognized **{fit['selected']['development']['correct']}/48** development performances. On the separate confirmation it recognized **{decision['candidate']}/30**. The live website control recognized **{decision['control']}/30**. See the code repository for every hold decision.")
        cells.insert(1,cells.pop())
    return {'cells':cells,'metadata':{'accelerator':'GPU','colab':{'name':'Fret_Source_Balanced_Training.ipynb','gpuType':'T4'},'kernelspec':{'name':'python3','display_name':'Python 3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}


if __name__=='__main__':
    (ROOT/'colab/Fret_Source_Balanced_Training.ipynb').write_text(json.dumps(build(),indent=1,ensure_ascii=False)+'\n')
