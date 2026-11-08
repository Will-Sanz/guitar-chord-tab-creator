"""Add remaining public Nikon annotations while preserving the frozen holdout."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from chord_geometry import transform_points
from finger_fret_pose import letterbox, load_data, read_points
import finger_fret_named as named
from supervised_model import sha256


def difference_hash(image):
    gray = np.asarray(image.convert('L').resize((9, 8)))
    return int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), 'big')


def prepare(base_data, named_data, raw, extra, labels_path, output):
    raw, extra, output = Path(raw), Path(extra), Path(output)
    if output.exists():
        raise FileExistsError(output)
    images, points, valid, rows, named_provenance = named.load(named_data, base_data)
    _, _, _, base_rows, base = load_data(base_data)
    source = json.loads((extra / 'download_manifest.json').read_text())
    for f in source['files']:
        if 'error' in f or sha256(extra / f['path']) != f['sha256']:
            raise ValueError('Supplemental source checksum mismatch')
    held_hashes = [difference_hash(Image.open(raw / row['image'])) for row in rows if row['split'] in ('valid', 'test')]
    crop_hashes = {hashlib.sha256(im.tobytes()).hexdigest() for im in images}
    labels = {str(i): [] for i in range(3)}
    for row in json.loads(Path(labels_path).read_text()):
        values = list(row.values())
        if len(values) == 2 and str(values[0]) in labels:
            labels[str(values[0])].append(str(values[1]))
    scene = next(row['scene_group'] for row in rows if row['image'].startswith('1/'))
    new_images, new_points, new_valid, new_rows = [], [], [], []
    files = sorted(extra.glob('*/*.jpg'), key=lambda p: (p.parent.name, int(p.stem[5:])))
    for file in files:
        image = Image.open(file).convert('RGB'); dh = difference_hash(image)
        rgb = np.asarray(image)
        box = read_points(file.with_name(file.stem + '_hand.csv'))
        if box.shape != (2, 2): raise ValueError('Invalid supplemental hand box')
        x0, y0 = box[0].astype(int); x1, y1 = box[1].astype(int)
        if not 0 <= x0 < x1 <= rgb.shape[1] or not 0 <= y0 < y1 <= rgb.shape[0]:
            raise ValueError('Supplemental hand box outside photo')
        crop = rgb[y0:y1, x0:x1]; canvas, matrix = letterbox(crop)
        target = np.zeros((11, 20, 2), np.float32); mask = np.zeros((11, 20), bool); outside = 0
        for suffix, count, channels in [('fingers', 4, range(4)), ('strings', 6, range(5, 11))]:
            p = np.loadtxt(file.with_name(file.stem + '_' + suffix + '.csv'), delimiter=',', ndmin=2)
            if p.shape != (count, 2) or not np.isfinite(p).all() or not np.all((p >= 0).all(1) | (p == -1).all(1)):
                raise ValueError('Supplemental marker schema changed')
            for j, c in enumerate(channels):
                if (p[j] >= 0).all():
                    if (p[j] < crop.shape[1::-1]).all():
                        target[c, 0] = transform_points([p[j]], matrix)[0]; mask[c, 0] = True
                    else: outside += 1
        fret = read_points(file.with_name(file.stem + '_frets.csv'))
        inside = (fret < crop.shape[1::-1]).all(1); outside += int((~inside).sum()); fret = fret[inside]
        if len(fret) > 20: raise ValueError('Too many supplemental fret references')
        target[4, :len(fret)] = transform_points(fret, matrix); mask[4, :len(fret)] = True
        digest = hashlib.sha256(canvas.tobytes()).hexdigest()
        reason = 'heldout_perceptual_neighbor' if any((dh ^ h).bit_count() <= 10 for h in held_hashes) else None
        if digest in crop_hashes: reason = 'duplicate_training_crop'
        if mask[:4].sum() < 2: reason = 'insufficient_finger_annotations'
        crop_hashes.add(digest)
        number = int(file.stem[5:]); group = file.parent.name
        chord = labels[group][number - 1] if number <= len(labels[group]) else None
        new_images.append(canvas); new_points.append(target); new_valid.append(mask)
        new_rows.append({'image': str(file.relative_to(extra)), 'raw_pack': 'supplemental', 'split': 'excluded' if reason else 'train',
                         'exclusion_reason': reason, 'scene_group': scene, 'chord': chord, 'crop': [int(x0), int(y0), int(x1), int(y1)],
                         'original_hw': list(rgb.shape[:2]), 'matrix': matrix.tolist(), 'image_sha256': sha256(file),
                         'outside_annotation_count': outside, 'finger_markers': int(mask[:4].sum()),
                         'warning': 'Missing chord label is excluded from chord-head fitting; marker annotations remain usable.'})
    all_rows = rows + new_rows
    assert all_rows[:len(base_rows)] == base_rows
    output.mkdir(parents=True)
    np.savez_compressed(output / 'inputs.npz', images=np.concatenate([images, np.stack(new_images)]),
                        points=np.concatenate([points, np.stack(new_points)]), valid=np.concatenate([valid, np.stack(new_valid)]))
    (output / 'manifest.json').write_text(json.dumps(all_rows, indent=2) + '\n')
    provenance = {'base': base, 'parent_named_inputs_sha256': named_provenance['inputs_sha256'],
                  'supplemental_manifest_sha256': sha256(extra / 'download_manifest.json'), 'inputs_sha256': sha256(output / 'inputs.npz'),
                  'manifest_sha256': sha256(output / 'manifest.json'), 'channels': list(named.CHANNELS), 'originals': len(all_rows),
                  'partitions': dict(Counter(r['split'] for r in all_rows)), 'exclusions': dict(Counter(r['exclusion_reason'] for r in new_rows if r['exclusion_reason'])),
                  'unlabeled_pose_training_photos': sum(r['split'] == 'train' and r['chord'] is None for r in all_rows),
                  'warning': 'Same frozen Google holdout; additional Nikon photos remain one unresolved training source family. Provisional row identities, no contact GT.'}
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(provenance), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-data', default='scratch/finger_fret_20261108/prepared')
    p.add_argument('--named-data', default='scratch/finger_fret_20261108/prepared_named')
    p.add_argument('--raw', default='scratch/finger_fret_20261108/albert_data')
    p.add_argument('--extra', default='scratch/finger_fret_20261108/albert_extra')
    p.add_argument('--labels', default='data/finger_fret_20261108/labels.json')
    p.add_argument('--output', default='scratch/finger_fret_20261108/prepared_full')
    a = p.parse_args(); prepare(a.base_data, a.named_data, a.raw, a.extra, a.labels, a.output)
