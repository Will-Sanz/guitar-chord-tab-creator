"""Fetch pinned public guitar annotations locally; never execute dataset code."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import urllib.request


def fetch(manifest, output):
    source = json.loads(Path(manifest).read_text())
    if source['source'] != 'https://github.com/LincLabUCCS/Albert' or not re.fullmatch('[0-9a-f]{40}', source['revision']):
        raise ValueError('Unsupported dataset identity')
    output = Path(output)
    for f in source['files']:
        p = PurePosixPath(f['path'])
        if (len(p.parts) != 2 or p.parts[0] not in ('0', '1', '2') or
                not re.fullmatch(r'image[1-9][0-9]*(?:_(?:fingers|frets|strings|hand))?\.(?:jpg|csv)', p.name)
                or not re.fullmatch('[0-9a-f]{64}', f['sha256']) or not re.fullmatch('[0-9a-f]{40}', f['git_blob'])
                or type(f['size']) is not int or not 0 < f['size'] < 30_000_000):
            raise ValueError('Invalid source file metadata')

    def download(f):
        path = output / f['path']
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == f['sha256']:
            return
        url = 'https://raw.githubusercontent.com/LincLabUCCS/Albert/' + source['revision'] + '/' + f['path']
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read(f['size'] + 1)
        blob = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        if len(data) != f['size'] or blob != f['git_blob'] or hashlib.sha256(data).hexdigest() != f['sha256']:
            raise ValueError('Source checksum mismatch: ' + f['path'])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.part'); temporary.write_bytes(data); temporary.replace(path)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, _ in enumerate(pool.map(download, source['files']), 1):
            if i % 100 == 0:
                print(f'{i}/{len(source["files"])} files verified', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'download_manifest.json').write_text(json.dumps(source, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='data/finger_fret_20261108/source_files.json')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    fetch(args.manifest, args.output)
