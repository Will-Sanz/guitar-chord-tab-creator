"""Restore the hash-pinned pretrained assets used by the upload site (no training data)."""
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def checked(blob, expected):
    if digest(blob) != expected:
        raise ValueError('Downloaded model checksum does not match the pinned experiment')
    return blob


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def put(path, blob, expected):
    checked(blob, expected)
    if path.exists():
        checked(path.read_bytes(), expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.download')
    temporary.write_bytes(blob)
    temporary.replace(path)


def main():
    receipt = json.loads((ROOT / 'results/guifir_geometry_2026_11_09/pretrained_assets.json').read_text())
    for asset in receipt['assets']:
        destination = ROOT / 'scratch/guifir_model_20261109/assets' / asset['model_file']
        if destination.exists():
            checked(destination.read_bytes(), asset['model_sha256'])
            continue
        archive = checked(fetch(asset['url']), asset['sha256'])
        with zipfile.ZipFile(io.BytesIO(archive)) as source:
            members = [name for name in source.namelist() if name.endswith('.onnx')]
            if len(members) != 1:
                raise ValueError('Unexpected pretrained archive contents')
            put(destination, source.read(members[0]), asset['model_sha256'])
    freeze = json.loads((ROOT / 'results/joint_hybrid_2026_11_09/evaluation_freeze.json').read_text())
    task = ROOT / 'models/hand_landmarker.task'
    if task.exists():
        checked(task.read_bytes(), freeze['local_assets']['models/hand_landmarker.task'])
    else:
        url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
        put(task, fetch(url), freeze['local_assets']['models/hand_landmarker.task'])
    path = 'scratch/joint_world_direct_20261109/hand_landmarks_detector.tflite'
    with zipfile.ZipFile(task) as source:
        put(ROOT / path, source.read('hand_landmarks_detector.tflite'), freeze['local_assets'][path])
    print('Pretrained web-model assets verified.')


if __name__ == '__main__':
    main()
