"""Pinned native F groups and official ImageNet ConvNeXt weights; no split mixing."""
import hashlib
import importlib.util
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'scratch/nine_goal_20261111'


def main():
    spec = importlib.util.spec_from_file_location('photos', ROOT / 'scripts/download_eight_chord_photos.py')
    photos = importlib.util.module_from_spec(spec); spec.loader.exec_module(photos)
    catalogs = list(ThreadPoolExecutor(3).map(photos.catalog, [(s, 'F') for s in ('train', 'valid', 'test')]))
    blocked = {Path(r['path']).name.split('.rf.')[0] for split, _, files in catalogs if split != 'train' for r in files}
    selected = {}
    for split, _, files in catalogs:
        if split == 'train':
            for row in sorted(files, key=lambda r: r['path']):
                group = Path(row['path']).name.split('.rf.')[0]
                if group not in blocked:
                    selected.setdefault(group, row)
    rows = []
    for group, row in selected.items():
        path = WORK / 'F' / Path(row['path']).name
        blob = path.read_bytes() if path.exists() else photos.fetch(f'{photos.BASE}/resolve/{photos.REV}/{row["path"]}')[0]
        digest = hashlib.sha256(blob).hexdigest()
        expected = row.get('lfs', {}).get('oid')
        assert expected and digest == expected, 'Source integrity mismatch'
        path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(blob)
        rows.append({'path': str(path.relative_to(ROOT)), 'remote': row['path'], 'source_group': group, 'chord': 'F', 'sha256': digest})
    WORK.mkdir(exist_ok=True)
    (WORK / 'F_manifest.json').write_text(json.dumps({'revision': photos.REV, 'rows': rows, 'blocked_groups': sorted(blocked)}, indent=2))
    target = WORK / 'convnext_tiny-983f1562.pth'
    if not target.exists():
        with urlopen('https://download.pytorch.org/models/convnext_tiny-983f1562.pth', timeout=120) as response:
            target.write_bytes(response.read())
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    assert digest.startswith('983f1562'), 'Official pretrained weight hash mismatch'
    print(json.dumps({'new_F_native_groups': len(rows), 'weights_sha256': digest}), flush=True)


if __name__ == '__main__':
    main()
