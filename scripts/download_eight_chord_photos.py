"""Acquire diverse, pinned eight-chord training photographs without augmentation duplicates."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import urllib.request
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'scratch/eight_chord_photos_20261109'
REV = '4781653699f22293e7ee6109871565595737b1a5'
BASE = 'https://huggingface.co/datasets/dduka/guitar-chords'
CHORDS = ('G', 'C', 'D', 'A', 'E', 'Em', 'Am', 'Dm')


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read(), response.headers.get('Link', '')


def catalog(pair):
    split, chord = pair
    url = f'https://huggingface.co/api/datasets/dduka/guitar-chords/tree/{REV}/{split}/{chord}?limit=1000'
    files = []
    while url:
        blob, links = fetch(url)
        files.extend(r for r in json.loads(blob) if r['type'] == 'file')
        following = re.search(r'<([^>]+)>;\s*rel="next"', links)
        url = following[1] if following else None
        if url and not url.startswith(f'https://huggingface.co/api/datasets/dduka/guitar-chords/tree/{REV}/'):
            raise ValueError('Unexpected pagination destination')
    return split, chord, files


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    destination = WORK / 'manifest.json'
    if destination.exists():
        rows = json.loads(destination.read_text())
        if any(hashlib.sha256((ROOT / r['path']).read_bytes()).hexdigest() != r['sha256'] for r in rows):
            raise ValueError('Existing broad photo download changed')
        print('Pinned broad photo training set verified.')
        return
    with ThreadPoolExecutor(max_workers=6) as pool:
        catalogs = list(pool.map(catalog, [(s, c) for s in ('train', 'valid', 'test') for c in CHORDS]))
    blocked = {Path(r['path']).name.split('.rf.')[0] for split, chord, files in catalogs if split != 'train' for r in files}
    exclusions = ROOT / 'scratch/hf_chords_20261108/exclude_sources.json'
    if exclusions.exists():
        blocked.update(json.loads(exclusions.read_text()))
    selected = []
    for split, chord, files in catalogs:
        if split != 'train':
            continue
        seen = set()
        for r in sorted(files, key=lambda x: hashlib.sha256(x['path'].encode()).hexdigest()):
            group = Path(r['path']).name.split('.rf.')[0]
            if group in blocked or group in seen:
                continue
            seen.add(group)
            selected.append({'remote': r['path'], 'chord': chord, 'source_group': group,
                             'git_blob_sha': r.get('oid'), 'lfs_sha256': r.get('lfs', {}).get('oid'),
                             'path': str((WORK / 'images' / chord / Path(r['path']).name).relative_to(ROOT))})
            if len(seen) >= 250:
                break
    def download(row):
        path = ROOT / row['path']
        blob = path.read_bytes() if path.exists() else fetch(f'{BASE}/resolve/{REV}/{quote(row["remote"])}')[0]
        digest = hashlib.sha256(blob).hexdigest()
        if row['lfs_sha256']:
            if digest != row['lfs_sha256']:
                raise ValueError('Pinned source SHA256 mismatch')
        elif row['git_blob_sha']:
            if hashlib.sha1(f'blob {len(blob)}\0'.encode() + blob).hexdigest() != row['git_blob_sha']:
                raise ValueError('Pinned source Git-blob mismatch')
        else:
            raise ValueError('Source does not provide a content identity')
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(blob)
        return {**row, 'sha256': digest}
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(download, selected))
    destination.write_text(json.dumps(rows, indent=2) + '\n')
    (WORK / 'catalogs.json').write_text(json.dumps(catalogs))
    counts = {c: sum(r['chord'] == c for r in rows) for c in CHORDS}
    print(json.dumps({'downloaded_original_groups': counts, 'reserved_or_overlay_groups_blocked': len(blocked)}), flush=True)


if __name__ == '__main__':
    main()
