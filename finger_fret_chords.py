"""Experimental semantic chord head: coordinates only, no RGB embeddings."""
import json
from pathlib import Path

import numpy as np

LABELS = ('C', 'G', 'D', 'unknown')
FEATURE_SIZE = 37
ARCHITECTURES = {'relative_visible_marker_grid37_softmax4_v1': 37, 'ordered_finger_board30_softmax4_v1': 30}


def relative_points(fingers, frets, strings):
    """Relative visible-marker layout, not ground-truth pad contacts or fret IDs."""
    fingers, frets, strings = [np.asarray(p, float).reshape(-1, 2) for p in (fingers, frets, strings)]
    if not all(np.isfinite(p).all() for p in (fingers, frets, strings)):
        raise ValueError('Nonfinite geometry')
    if not 2 <= len(fingers) <= 4 or len(frets) < 2 or len(strings) != 6:
        return None
    # Source string annotation order is physical low E first; automatic callers must calibrate it.
    v = (strings[-1] - strings[0]) / 5
    _, _, directions = np.linalg.svd(frets - frets.mean(0), full_matrices=False)
    u = directions[0]
    if np.dot(u, frets.mean(0) - strings.mean(0)) < 0:
        u = -u
    basis = np.c_[u, v]
    if np.linalg.norm(v) < 1 or abs(np.linalg.det(basis)) < .2 * np.linalg.norm(v):
        return None
    inverse = np.linalg.inv(basis)
    string_xy = (strings - strings[0]) @ inverse.T
    if np.any(np.diff(string_xy[:, 1]) <= 0) or np.max(np.abs(string_xy[:, 0])) > np.linalg.norm(v):
        return None
    fret_x = np.sort(((frets - strings[0]) @ inverse.T)[:, 0])
    fret_x = fret_x[fret_x > 0]
    if len(fret_x) < 2:
        return None
    gap = float(np.median(np.diff(fret_x[:4])))
    if gap < 2:
        return None
    xy = (fingers - strings[0]) @ inverse.T
    xy[:, 0] /= gap
    if np.max(np.abs(xy)) > 12:
        return None
    return xy


def geometry_features(fingers, frets, strings):
    xy = relative_points(fingers, frets, strings)
    if xy is None:
        return np.zeros(FEATURE_SIZE, np.float32), False
    centers = np.array([(x, s) for x in np.arange(6) + .5 for s in range(6)])
    d = ((xy[:, None] - centers[None]) / [.5, .7]) ** 2
    occupancy = np.exp(-d.sum(2) / 2).max(0)
    return np.r_[occupancy, len(xy) / 4].astype(np.float32), True


def predict(features, available, state):
    x = (np.asarray(features) - state['mean']) / state['std']
    z = x @ state['weight'].T + state['bias']
    z -= z.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    indices = p.argmax(1)
    indices[(p.max(1) < float(state['threshold'])) | ~np.asarray(available, bool)] = 3
    return indices, p


def metrics(truth, predictions):
    matrix = np.zeros((4, 4), int)
    for y, p in zip(truth, predictions):
        matrix[int(y), int(p)] += 1
    rows = {}
    for i, name in enumerate(LABELS):
        tp, total, called = matrix[i, i], matrix[i].sum(), matrix[:, i].sum()
        rows[name] = {'correct': int(tp), 'total': int(total), 'recall': float(tp / max(total, 1)),
                      'f1': float(2 * tp / max(total + called, 1))}
    return {'confusion_matrix': matrix.tolist(), 'labels': list(LABELS), 'per_class': rows,
            'target_macro_f1': float(np.mean([rows[name]['f1'] for name in LABELS[:3]])),
            'target_correct': int(np.trace(matrix[:3, :3])), 'target_total': int(matrix[:3].sum()),
            'target_coverage': float(matrix[:3, :3].sum() / max(matrix[:3].sum(), 1))}


def fit(features, available, rows, validation_features, validation_available, validation_rows, output,
        architecture='relative_visible_marker_grid37_softmax4_v1', sample_weights=None, minimum_recall=None):
    import torch
    from supervised_train import seed_all
    seed_all(581); torch.set_num_threads(4)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    size = ARCHITECTURES[architecture]
    if features.shape != (len(rows), size) or validation_features.shape != (len(validation_rows), size):
        raise ValueError('Feature schema mismatch')
    y = np.array([LABELS.index(r['chord']) if r['chord'] in LABELS[:3] else 3 for r in rows])
    vy = np.array([LABELS.index(r['chord']) if r['chord'] in LABELS[:3] else 3 for r in validation_rows])
    x = features[available]; y = y[available]
    if len(set(y)) != 4:
        raise ValueError('Missing training class')
    sw = np.ones(len(y), np.float32) if sample_weights is None else np.asarray(sample_weights, np.float32)[available]
    if not np.isfinite(sw).all() or np.any(sw <= 0):
        raise ValueError('Invalid sample weights')
    if sample_weights is None:
        mean, std = x.mean(0), x.std(0).clip(.05)
    else:
        mean = np.average(x, axis=0, weights=sw)
        std = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=sw)).clip(.05)
    tx = torch.from_numpy(((x - mean) / std).astype(np.float32)); ty = torch.from_numpy(y)
    counts = np.bincount(y, weights=sw, minlength=4)
    weights = torch.from_numpy((sw.sum() / (4 * counts)).astype(np.float32))
    states, records = [], []
    for regularization in (0., .01, .1):
        seed_all(581); layer = torch.nn.Linear(size, 4)
        optimizer = torch.optim.Adam(layer.parameters(), lr=.03)
        for _ in range(500):
            optimizer.zero_grad(set_to_none=True)
            if sample_weights is None:
                loss = torch.nn.functional.cross_entropy(layer(tx), ty, weight=weights)
            else:
                loss = (torch.nn.functional.cross_entropy(layer(tx), ty, weight=weights, reduction='none') * torch.from_numpy(sw)).sum() / sw.sum()
            loss = loss + regularization * layer.weight.square().mean()
            loss.backward(); optimizer.step()
        state = {'mean': mean, 'std': std, 'weight': layer.weight.detach().numpy(), 'bias': layer.bias.detach().numpy()}
        for threshold in (.4, .6, .8):
            state = {**state, 'threshold': np.array(threshold)}
            prediction, _ = predict(validation_features, validation_available, state)
            score = metrics(vy, prediction)
            records.append({'regularization': regularization, 'threshold': threshold, 'validation': score})
            states.append(state)
    eligible = [i for i, record in enumerate(records) if all(record['validation']['per_class'][name]['recall'] >= floor
                for name, floor in (minimum_recall or {}).items())]
    if minimum_recall:
        best = max(eligible or range(len(records)), key=lambda i: (records[i]['validation']['per_class']['C']['recall'],
                   records[i]['validation']['target_macro_f1'], records[i]['threshold']))
    else:
        best = max(range(len(records)), key=lambda i: (records[i]['validation']['target_macro_f1'], records[i]['threshold']))
    metadata = {'architecture': architecture, 'labels': list(LABELS), 'guard_passed': bool(eligible), 'minimum_validation_recall': minimum_recall,
                'selected': records[best], 'selection': records, 'seed': 581,
                'warning': 'Coordinate-only semantic classification; no contact/pressure guarantee. Validation uses predicted fingers and annotated board references.'}
    np.savez(output, **states[best], metadata=np.array(json.dumps(metadata)))
    return states[best], metadata


def load(path):
    with np.load(path, allow_pickle=False) as a:
        state = {k: a[k] for k in ('mean', 'std', 'weight', 'bias', 'threshold')}
        meta = json.loads(str(a['metadata']))
    size = ARCHITECTURES.get(meta.get('architecture'))
    if (size is None or meta.get('labels') != list(LABELS)
            or state['mean'].shape != (size,) or state['std'].shape != (size,)
            or state['weight'].shape != (4, size) or state['bias'].shape != (4,) or state['threshold'].shape != ()
            or any(not np.isfinite(v).all() for v in state.values()) or np.any(state['std'] <= 0)
            or not 0 <= state['threshold'] <= 1):
        raise ValueError('Invalid semantic geometry checkpoint')
    return state, meta
