"""Fetch pinned public training-only Keck images for the eight-chord experiment."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'scratch/basic_chords_rgb_20261109'
REVISION = '4119743ef90f8769a950e15a9a3e6967e476ebcc'
REPOSITORY = 'manuelkeck/Guitar_Chord_Classifier'


def fetch(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'cis581-educational-model-experiment'})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    manifest = WORK / 'download_manifest.json'
    if manifest.exists():
        rows = json.loads(manifest.read_text())
        if any(hashlib.sha256((ROOT / r['path']).read_bytes()).hexdigest() != r['sha256'] for r in rows):
            raise ValueError('Existing download changed')
        print('Existing pinned training images verified.')
        return
    cached = ROOT / 'scratch/ta_feedback_20261108/keck_tree.json'
    tree = json.loads(cached.read_text() if cached.exists() else fetch(f'https://api.github.com/repos/{REPOSITORY}/git/trees/{REVISION}?recursive=1'))
    if tree['sha'] != REVISION or tree.get('truncated'):
        raise ValueError('Unexpected source tree')
    rows = []
    for chord, limit in [('A', 120), ('E', 120), ('Em', 120), ('Am', 120), ('Dm', 120), ('None', 100)]:
        files = [r for r in tree['tree'] if r['type'] == 'blob' and r['path'].startswith(f'data/images/training/{chord}/') and r['path'].lower().endswith('.jpg')]
        files.sort(key=lambda r: hashlib.sha256(r['path'].encode()).hexdigest())
        for record in files[:limit]:
            rows.append({'remote': record['path'], 'git_blob_sha': record['sha'], 'chord': 'unknown' if chord == 'None' else chord,
                         'path': str((WORK / 'images' / chord / Path(record['path']).name).relative_to(ROOT))})
    def download(row):
        path = ROOT / row['path']
        blob = path.read_bytes() if path.exists() else fetch(f'https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{row["remote"]}')
        header = f'blob {len(blob)}\0'.encode()
        if hashlib.sha1(header + blob).hexdigest() != row['git_blob_sha']:
            raise ValueError('Source image does not match the pinned Git blob')
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(blob)
        return {**row, 'sha256': hashlib.sha256(blob).hexdigest()}
    with ThreadPoolExecutor(max_workers=6) as pool:
        complete = list(pool.map(download, rows))
    manifest.write_text(json.dumps(complete, indent=2) + '\n')
    print(f'Verified {len(complete)} training images. Raw images remain ignored.')


if __name__ == '__main__':
    main()
