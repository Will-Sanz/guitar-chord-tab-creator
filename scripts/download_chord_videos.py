"""Acquire the pinned Albert originals and frame labels; keep source media ignored."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'scratch/eight_chord_videos_20261109'
REV = '5d4a447eda666c6010b0ecee5f49416d1ea910f2'


def fetch(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    cache = ROOT / 'scratch/finger_fret_20261108/LincLabUCCS_Albert_tree.json'
    tree = json.loads(cache.read_text() if cache.exists() else fetch(f'https://api.github.com/repos/LincLabUCCS/Albert/git/trees/{REV}?recursive=1'))
    if tree['sha'] != REV or tree.get('truncated'):
        raise ValueError('Unexpected pinned source tree')
    files = [r for r in tree['tree'] if r['type'] == 'blob' and r['path'].startswith('videos/') and ('_labels.xlsx' in r['path'] or r['path'].endswith('.mov') and '_output' not in r['path'])]
    def download(record):
        path = WORK / record['path']
        for attempt in range(3):
            try:
                blob = path.read_bytes() if path.exists() else fetch(f'https://raw.githubusercontent.com/LincLabUCCS/Albert/{REV}/{record["path"]}')
                header = f'blob {len(blob)}\0'.encode()
                if len(blob) != record['size'] or hashlib.sha1(header + blob).hexdigest() != record['sha']:
                    raise ValueError('Source file differs from pinned Git blob')
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    temp = path.with_suffix('.download'); temp.write_bytes(blob); temp.replace(path)
                return {'path': record['path'], 'bytes': len(blob), 'sha256': hashlib.sha256(blob).hexdigest(), 'git_blob_sha': record['sha']}
            except (OSError, ValueError):
                if attempt == 2:
                    raise
    complete = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(download, files):
            complete.append(row)
            print('verified', row['path'], row['bytes'], flush=True)
    (WORK / 'download_manifest.json').write_text(json.dumps({'source': 'https://github.com/LincLabUCCS/Albert', 'revision': REV, 'files': complete}, indent=2) + '\n')
    code = fetch('https://raw.githubusercontent.com/AlbertMitjans/chord-detection/a91d4d7d38ab0587d47982ce1943cd04defb32e4/video.py')
    (WORK / 'source_video.py.txt').write_bytes(code)
    print('All source media and labels verified; no raw media committed.')


if __name__ == '__main__':
    main()
