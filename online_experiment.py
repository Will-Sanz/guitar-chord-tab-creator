"""Three-chord tutorial-training pilot; all evaluation is development-only.

Reuse the existing features and 3-NN. Keep instructors and original recordings
in one split. No default model, original result, or proposal is overwritten.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import urllib.request

import cv2
import numpy as np

from core import appearance_features, knn, metrics
from predict import crop_roi

ROOT = Path(__file__).resolve().parent
LABELS = ('G', 'C', 'D')
CONFIGS = (('broad_gray', 'broad_roi', 0.),
           ('tight_gray', 'tight_roi', 0.),
           ('tight_edges', 'tight_roi', 1.),
           ('background_control', 'background_roi', 0.))


def hog_features(bgr):
    """Fixed unsigned gradient orientations with OpenCV's default L2-Hys norm."""
    if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size:
        raise ValueError('Expected a nonempty uint8 BGR image')
    gray = cv2.cvtColor(cv2.resize(bgr, (64, 64)), cv2.COLOR_BGR2GRAY)
    return cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9).compute(gray).reshape(-1)


def alignment_matrix(quad, shape):
    """Map third-fret/nut corners, clockwise from upper third fret, to one view."""
    points = np.asarray(quad, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all() or np.any((points < 0) | (points > 1)):
        raise ValueError('Need four finite normalized fretboard corners')
    edges = np.roll(points, -1, axis=0) - points
    crosses = edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1] - edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0]
    if np.any(crosses <= 1e-5):
        raise ValueError('Fretboard corners must form a clockwise convex quadrilateral')
    h, w = shape[:2]
    target = np.float32([[56, 56], [200, 56], [200, 120], [56, 120]])
    return cv2.getPerspectiveTransform(points * np.float32([w, h]), target)


def align_fretboard(frame, quad):
    # shortcut: static manual anchors, upgrade to tracking before testing camera motion.
    matrix = alignment_matrix(quad, frame.shape)
    return cv2.warpPerspective(frame, matrix, (256, 192), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def validate_protocol(rows):
    if not rows:
        raise ValueError('Need labeled intervals')
    groups = {}
    crops = {}
    for row in rows:
        if row['chord'] not in LABELS or row['split'] not in ('train', 'valid'):
            raise ValueError('Unsupported chord or split')
        start, end = row['start'], row['end']
        if not (np.isfinite([start, end]).all() and 0 <= start < end):
            raise ValueError('Invalid interval')
        for field in ('creator_group', 'source_group', 'video'):
            key = (field, row[field])
            if key in groups and groups[key] != row['split']:
                raise ValueError(f'{field} crosses splits: {row[field]}')
            groups[key] = row['split']
        for field in ('broad_roi', 'tight_roi', 'background_roi'):
            roi = tuple(row[field])
            crop_roi(np.zeros((100, 100, 3), np.uint8), roi)
            key = (row['creator_group'], field)
            if key in crops and crops[key] != roi:
                raise ValueError('Crop must be shared across chords for each creator')
            crops[key] = roi
    for split in ('train', 'valid'):
        if {r['chord'] for r in rows if r['split'] == split} != set(LABELS):
            raise ValueError('Every split must cover G, C, D')


def download_sources(sources):
    for source in sources:
        dest = ROOT / source['video']
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            # Partial downloads never become a usable source file.
            with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=dest.name + '.',
                                             suffix='.partial', delete=False) as stream:
                partial = Path(stream.name)
            try:
                with urllib.request.urlopen(source['download_url'], timeout=60) as response:
                    with partial.open('wb') as stream:
                        while chunk := response.read(1024 * 1024):
                            stream.write(chunk)
                check_source(partial, source)
                partial.replace(dest)
            finally:
                partial.unlink(missing_ok=True)
        check_source(dest, source)


def check_source(path, source):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != source['sha256']:
        raise ValueError(f'Source hash mismatch: {path}')
    return digest


def extract(rows, alignment=None, hog=False):
    if not isinstance(hog, bool):
        raise ValueError('hog must be true or false')
    names = [name for name, _, _ in CONFIGS]
    if hog:
        names += ['tight_hog']
    if alignment is not None:
        names += ['aligned_gray', 'aligned_edges']
        for row in rows:
            alignment_matrix(alignment['quads'][row['source_group']], (100, 100, 3))
    samples, descriptors, panels = [], {name: [] for name in names}, []
    pixel_splits = {}
    for row in rows:
        cap = cv2.VideoCapture(str(ROOT / row['video']))
        if not cap.isOpened():
            raise ValueError(f'Cannot open {row["video"]}')
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError('Invalid frame rate')
            if row['end'] > cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps + .05:
                raise ValueError('Interval exceeds video duration')
            for index, seconds in enumerate(np.arange(row['start'], row['end'], .5)):
                cap.set(cv2.CAP_PROP_POS_MSEC, float(seconds) * 1000)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f'Cannot decode {row["video"]} at {seconds}')
                digest = hashlib.sha256(str(frame.shape).encode() + frame.tobytes()).hexdigest()
                if digest in pixel_splits and pixel_splits[digest] != row['split']:
                    raise ValueError('Exact decoded frame crosses splits')
                pixel_splits[digest] = row['split']
                samples.append({**row, 'seconds': float(seconds)})
                crops = {}
                for name, roi, weight in CONFIGS:
                    crop = crop_roi(frame, row[roi])[0]
                    gray, edge, _ = appearance_features(crop)
                    descriptors[name].append(np.r_[gray, edge * weight])
                    crops[name] = crop
                if hog:
                    descriptors['tight_hog'].append(hog_features(crops['tight_gray']))
                if alignment is not None:
                    crop = align_fretboard(frame, alignment['quads'][row['source_group']])
                    gray, edge, _ = appearance_features(crop)
                    descriptors['aligned_gray'].append(np.r_[gray, edge * 0.])
                    descriptors['aligned_edges'].append(np.r_[gray, edge])
                    crops['aligned_gray'] = crop
                if index == 0:
                    panels.append((row, crops))
        finally:
            cap.release()
    return samples, {k: np.asarray(v) for k, v in descriptors.items()}, panels


def evaluate(samples, features):
    train = [i for i, row in enumerate(samples) if row['split'] == 'train']
    valid = [i for i, row in enumerate(samples) if row['split'] == 'valid']
    y = np.array([row['chord'] for row in samples])
    predictions = [knn(features[train], y[train], features[i], 3)[0] for i in valid]
    grouped = {}
    for i, pred in zip(valid, predictions):
        key = samples[i]['source_group']
        group = grouped.setdefault(key, {'truths': [], 'predictions': []})
        group['truths'].append(str(y[i]))
        group['predictions'].append(pred)
    sources = []
    for key, group in grouped.items():
        truths = list(dict.fromkeys(group['truths']))
        source = {'source_group': key, 'truth': truths[0] if len(truths) == 1 else None,
                  'majority_prediction': Counter(group['predictions']).most_common(1)[0][0]}
        if len(truths) > 1:
            source['truth_labels'] = truths
        sources.append(source)
    mixed = any(source['truth'] is None for source in sources)
    result = {**metrics(y[valid].tolist(), predictions, labels=LABELS), 'sources': sources,
              'source_majority_accuracy': None if mixed else
              sum(r['truth'] == r['majority_prediction'] for r in sources) / len(sources)}
    if mixed:
        result['source_majority_note'] = 'Not applicable: a recording contains multiple chord labels; use frame metrics.'
    return result, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--protocol', type=Path, default=ROOT / 'data/online_pilot/protocol.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    if protocol.get('valid_for_evaluation') is False:
        raise ValueError('Protocol is marked invalid for evaluation')
    validate_protocol(protocol['intervals'])
    if args.output.exists():
        raise FileExistsError('Choose a new result directory')
    if args.download:
        download_sources(protocol['online_sources'])
    used = {r['video'] for r in protocol['intervals']}
    hashes = {}
    for source in protocol['online_sources'] + protocol['local_sources']:
        if source['video'] in used:
            digest = check_source(ROOT / source['video'], source)
            hashes[source['video']] = digest
    if set(hashes) != used:
        raise ValueError('Every scored video needs a pinned source hash')
    if len(set(hashes.values())) != len(hashes):
        raise ValueError('Byte-identical videos in the protocol')
    samples, descriptors, panels = extract(protocol['intervals'], protocol.get('alignment'), hog=protocol.get('hog', False))
    results, predictions = {}, {}
    for name, features in descriptors.items():
        results[name], predictions[name] = evaluate(samples, features)
    args.output.mkdir(parents=True)
    summary = {'protocol': protocol, 'source_sha256': hashes,
               'sample_hz': 2, 'k': 3, 'counts': dict(Counter(r['split'] for r in samples)),
               'opencv_version': cv2.__version__, 'numpy_version': np.__version__,
               'results': results, 'test_evaluated': False}
    (args.output / 'metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
    valid = [r for r in samples if r['split'] == 'valid']
    fields = ['video', 'source_group', 'seconds', 'chord']
    with (args.output / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields + list(predictions))
        writer.writeheader()
        for i, row in enumerate(valid):
            writer.writerow({**{key: row[key] for key in fields},
                             **{name: values[i] for name, values in predictions.items()}})
    (args.output / 'sample_manifest.json').write_text(json.dumps(samples, indent=2) + '\n')
    # One shared visual audit per interval, without adding labels to classifier inputs.
    canvas = np.full((len(panels) * 180, 920, 3), 245, np.uint8)
    for i, (row, crops) in enumerate(panels):
        cv2.putText(canvas, f'{row["split"]} {row["chord"]} {row["start"]}s', (8, i * 180 + 24), 0, .6, (0, 0, 0), 1)
        for j, name in enumerate(('broad_gray', 'tight_gray', 'background_control')):
            canvas[i * 180 + 35:i * 180 + 170, j * 305:j * 305 + 300] = cv2.resize(crops[name], (300, 135))
    if not cv2.imwrite(str(args.output / 'crop_audit.jpg'), canvas):
        raise OSError('Could not write crop audit')
    if 'alignment' in protocol:
        canvas = np.full((len(panels) * 180, 620, 3), 245, np.uint8)
        for i, (row, crops) in enumerate(panels):
            cv2.putText(canvas, f'{row["split"]} {row["chord"]}: crop / aligned', (8, i * 180 + 24), 0, .55, (0, 0, 0), 1)
            for j, name in enumerate(('tight_gray', 'aligned_gray')):
                canvas[i * 180 + 35:i * 180 + 170, j * 310:j * 310 + 300] = cv2.resize(crops[name], (300, 135))
        if not cv2.imwrite(str(args.output / 'alignment_audit.jpg'), canvas):
            raise OSError('Could not write alignment audit')
    print(json.dumps({name: {key: value[key] for key in ('n', 'accuracy', 'macro_f1', 'source_majority_accuracy')}
                      for name, value in results.items()}, indent=2))


if __name__ == '__main__':
    main()
