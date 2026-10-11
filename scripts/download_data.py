"""Fetch a pinned, deterministic five-chord pilot subset; see data/SOURCES.md."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
REV = '4781653699f22293e7ee6109871565595737b1a5'
BASE = 'https://huggingface.co/datasets/dduka/guitar-chords'
CHORDS = ['G', 'C', 'D', 'Em', 'Am']

def get(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()

def main():
    records = []
    for split, limit in [('train', 60), ('valid', 20), ('test', 20)]:
        for chord in CHORDS:
            url = f'https://huggingface.co/api/datasets/dduka/guitar-chords/tree/{REV}/{split}/{chord}?limit=1000'
            files = [x['path'] for x in json.loads(get(url)) if x['type'] == 'file']
            files.sort(key=lambda p: hashlib.sha256(p.encode()).hexdigest())
            for remote in files[:limit]:
                records.append({'remote': remote, 'split': split, 'chord': chord,
                                'path': 'data/images/' + remote})
    def fetch(row):
        dest = ROOT / row['path']
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            blob = get(f'{BASE}/resolve/{REV}/{quote(row["remote"])}')
            dest.write_bytes(blob)
        row['sha256'] = hashlib.sha256(dest.read_bytes()).hexdigest()
        return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(fetch, records))
    (ROOT/'data/image_manifest.json').write_text(json.dumps(records, indent=2)+'\n')
    print(f'Downloaded {len(records)} images at revision {REV}', flush=True)

if __name__ == '__main__':
    main()
