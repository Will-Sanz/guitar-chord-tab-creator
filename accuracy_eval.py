"""Shared hold-level evaluation for the November 19 accuracy work.

A "hold" is one sustained chord window. Each window is sampled at 5 Hz for one
second (five frames) by default, the five probability vectors are averaged and
the hold is correct when the arg-max equals the label and clears the cutoff.
This matches results/balanced_nine_2026_11_11/PROTOCOL.md.
"""
import json
from pathlib import Path
import cv2
import numpy as np
from predict import crop_roi
from supervised_model import prepare_rgb

CHORDS = ('G', 'C', 'D', 'A', 'E', 'Em', 'Am', 'Dm', 'F')
CUTOFF = .4


def sample_hold(cap, start, roi, frames=5, rate=5.):
    images = []
    for k in range(frames):
        cap.set(cv2.CAP_PROP_POS_MSEC, (start + k / rate) * 1000)
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f'Undecodable frame at {start + k / rate:.2f}s')
        crop, _ = crop_roi(frame, roi)
        images.append(prepare_rgb(crop))
    return np.stack(images)


def load_holds(spec_path, video_dir, frames=5):
    """spec: {source: {video, roi or rois{chord}, holds: [[chord, start], ...]}}"""
    spec = json.loads(Path(spec_path).read_text())
    rows, images = [], []
    for source, item in spec.items():
        cap = cv2.VideoCapture(str(Path(video_dir) / item['video']))
        try:
            for n, hold in enumerate(item['holds']):
                chord, start = hold[:2]
                roi = tuple(hold[2] if len(hold) > 2 else item.get('rois', {}).get(chord, item.get('roi')))
                ims = sample_hold(cap, float(start), roi, frames)
                for k, im in enumerate(ims):
                    rows.append({'source': source, 'chord': chord, 'hold_id': f'{source}_{chord}_{n}', 'frame': k})
                    images.append(im)
        finally:
            cap.release()
    return rows, np.stack(images)


def score(rows, probabilities, labels):
    """labels: class order of the probability columns; 'unknown' may be present."""
    labels = list(labels)
    holds = {}
    for r, p in zip(rows, probabilities):
        holds.setdefault(r['hold_id'], {'source': r['source'], 'chord': r['chord'], 'p': []})['p'].append(p)
    ledger, per_class, per_source = [], {}, {}
    for hid, h in holds.items():
        mean = np.mean(h['p'], 0)
        top = int(mean.argmax())
        pred = labels[top] if mean[top] >= CUTOFF else 'unknown'
        ok = pred == h['chord']
        ledger.append({'hold_id': hid, 'source': h['source'], 'truth': h['chord'], 'prediction': pred,
                       'confidence': float(mean[top])})
        c = per_class.setdefault(h['chord'], [0, 0]); c[0] += ok; c[1] += 1
        s = per_source.setdefault(h['source'], [0, 0]); s[0] += ok; s[1] += 1
    correct = sum(x['truth'] == x['prediction'] for x in ledger)
    return {'correct': correct, 'total': len(ledger), 'accuracy': correct / len(ledger),
            'per_class': {k: f'{a}/{b}' for k, (a, b) in per_class.items()},
            'per_source': {k: f'{a}/{b}' for k, (a, b) in per_source.items()}, 'holds': ledger}
