"""Package the frozen confirmation crops and their scorer for the private Colab notebook."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
COHORT = Path('results/award_confirmation_2026_12_03')
EXPERIMENT = Path('results/award_followup_2026_12_03')


def main():
    source = ROOT / 'scratch/award_confirmation/frozen'
    dest = ROOT / 'scratch/award_confirmation/fret-30-confirmation.zip'
    freeze = json.loads((ROOT / COHORT / 'freeze.json').read_bytes())
    registration = json.loads((ROOT / EXPERIMENT / 'preregistration.json').read_bytes())
    web_model = json.loads((ROOT / 'web/model.json').read_bytes())
    files = {name: ROOT / name for name in [COHORT / 'manifest.json', COHORT / 'protocol.md',
             COHORT / 'freeze.json', EXPERIMENT / 'preregistration.json', Path('web/model.json'),
             Path('web') / web_model['file'], Path('colab/score_confirmation.py'),
             Path('colab/score_frozen_test.py'), Path('colab/source_balanced_head.py'),
             Path('colab/ten_chord_study.py'), Path('supervised_model.py')]}
    for name, digest in [('fields.npy', freeze['fields_npy_sha256']), ('rows.json', freeze['rows_json_sha256'])]:
        local = source / name
        if hashlib.sha256(local.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Frozen {name} changed')
        files[Path('frozen') / name] = local
    if hashlib.sha256((ROOT / 'web' / web_model['file']).read_bytes()).hexdigest() != registration['control_onnx_sha256']:
        raise ValueError('The website control differs from the registered weights')
    with zipfile.ZipFile(dest, 'w') as pack:
        for name, path in sorted(files.items()):
            item = zipfile.ZipInfo(name.as_posix(), date_time=(2026, 12, 3, 0, 0, 0))
            pack.writestr(item, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    checksum = hashlib.sha256(dest.read_bytes()).hexdigest()
    info = {'name': dest.name, 'sha256': checksum, 'size': dest.stat().st_size}
    (ROOT / EXPERIMENT / 'confirmation_inputs.json').write_text(json.dumps(info, indent=2)+'\n')
    print(dest.name, checksum, info['size'])


if __name__ == '__main__':
    main()
