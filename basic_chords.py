"""Eight basic chords plus an explicit other-chord output, using frozen hybrid joints."""
import json
from pathlib import Path
import numpy as np
from supervised_model import prepare_rgb, sha256
from upload_tabs import CHORDS, UNKNOWN

LABELS = (*CHORDS, UNKNOWN)
MODEL = Path('results/basic_chords_2026_11_09/model.npz')
DESCRIPTOR = 'rtm2D220_world3D220_presence1_v1'


def fit(x, rows, gamma=1., regularization=1.):
    from scipy.linalg import cho_factor, cho_solve
    from joint_graph_experiment import weights, distance
    if x.shape != (len(rows), 441) or not np.isfinite(x).all() or set(r['chord'] for r in rows) != set(LABELS):
        raise ValueError('Expected finite hybrid features and all eight chords plus other-chord examples')
    w = weights(rows)
    mean = np.average(x, axis=0, weights=w)
    std = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w)).clip(.05)
    z = ((x - mean) / std).clip(-12, 12).astype(np.float64)
    target = np.eye(len(LABELS))[[LABELS.index(r['chord']) for r in rows]]
    kernel = np.exp(-gamma * distance(z, z))
    kernel.flat[::len(z) + 1] += regularization / w
    return {'mean': mean, 'std': std, 'centers': z, 'coef': cho_solve(cho_factor(kernel, lower=True), target),
            'gamma': np.array(gamma), 'regularization': np.array(regularization),
            'labels': np.array(LABELS), 'descriptor': np.array(DESCRIPTOR)}


def predict(x, state, available=None):
    from joint_graph_experiment import distance
    if x.ndim != 2 or x.shape[1] != 441 or not np.isfinite(x).all():
        raise ValueError('Expected finite N×441 hybrid features')
    z = ((x - state['mean']) / state['std']).clip(-12, 12)
    scores = np.exp(-float(state['gamma']) * distance(z, state['centers'])) @ state['coef']
    p = np.maximum(scores, 0)
    empty = p.sum(1) == 0
    p[empty] = 1
    p /= p.sum(1, keepdims=True)
    if available is not None:
        p[~np.asarray(available, bool)] = np.eye(len(LABELS))[-1]
    return p


def calls(p):
    labels = p.argmax(1)
    labels[p.max(1) < .4] = len(LABELS) - 1
    return labels


def load_model(path):
    with np.load(path, allow_pickle=False) as z:
        state = {k: z[k] for k in z.files}
    if tuple(state['labels']) != LABELS or str(state['descriptor']) != DESCRIPTOR:
        raise ValueError('Unsupported chord labels or joint descriptor')
    if state['mean'].shape != (441,) or state['std'].shape != (441,) or np.any(state['std'] <= 0) or state['centers'].ndim != 2 or state['centers'].shape[1] != 441 or not len(state['centers']) or state['coef'].shape != (len(state['centers']), len(LABELS)):
        raise ValueError('Invalid model shapes')
    if any(not np.isfinite(v).all() for k, v in state.items() if k not in ('labels', 'descriptor')) or float(state['gamma']) <= 0 or float(state['regularization']) <= 0:
        raise ValueError('Invalid model values')
    return state


class BasicPredictor:
    labels = CHORDS

    def __init__(self, model=MODEL):
        from upload_tabs import HybridPredictor
        # Reuse the hash-checked frozen joint pipeline; its three-chord state remains archived.
        original = HybridPredictor()
        self.encoder = original.encoder
        self.state = load_model(model)
        receipt = json.loads((Path(model).parent / 'model_receipt.json').read_text())
        if sha256(model) != receipt['sha256']:
            raise ValueError('Eight-chord checkpoint changed')
        self.metadata = {'name': 'Eight basic chords / frozen 2D + 3D joints', 'labels': list(CHORDS),
                         'model_sha256': sha256(model), 'experimental': True}

    def predict_bgr(self, crop):
        x, available = self.encoder.features(prepare_rgb(crop))
        p = predict(x[None], self.state, np.array([available]))
        return LABELS[int(calls(p)[0])], float(p[0].max())
