"""Eight-chord image + joint model; separate from the frozen three-chord candidate."""
import json
from pathlib import Path
import numpy as np
from basic_chords import LABELS, calls
from supervised_model import normalized, prepare_rgb, sha256

ROOT = Path('results/basic_chords_rgb_2026_11_09')
BACKBONE = Path('scratch/supervised_models/mobilenet_v2-b0353104.pth')
BACKBONE_SHA = 'b03531047ffacf1e2488318dcd2aba1126cde36e3bfe1aa5cb07700aeeee9889'
DESCRIPTOR = 'hybrid441_mobilenet1280_v1'
SIZE = 1721


class Encoder:
    def __init__(self):
        import torch
        from supervised_train import pretrained
        from upload_tabs import HybridPredictor
        torch.set_num_threads(4)
        if sha256(BACKBONE) != BACKBONE_SHA:
            raise ValueError('Image backbone changed')
        self.rgb = pretrained(BACKBONE)
        self.joints = HybridPredictor().encoder

    def features(self, rgb, joints=None):
        import torch
        if joints is None:
            joints, _ = self.joints.features(rgb)
        with torch.inference_mode():
            features = self.rgb.features(torch.from_numpy(normalized(rgb[None]))).mean((2, 3))[0].numpy()
        return np.r_[joints, features].astype(np.float32)


def fit(x, rows):
    from scipy.linalg import cho_factor, cho_solve
    from joint_graph_experiment import weights, distance
    if x.shape != (len(rows), SIZE) or not np.isfinite(x).all() or set(r['chord'] for r in rows) != set(LABELS):
        raise ValueError('Invalid image/joint training features or class support')
    w = weights(rows)
    mean = np.average(x, axis=0, weights=w)
    std = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w)).clip(.05)
    z = ((x - mean) / std).clip(-12, 12).astype(np.float64)
    target = np.eye(len(LABELS))[[LABELS.index(r['chord']) for r in rows]]
    kernel = np.exp(-distance(z, z)); kernel.flat[::len(z) + 1] += 1 / w
    return {'mean': mean, 'std': std, 'centers': z, 'coef': cho_solve(cho_factor(kernel, lower=True), target),
            'labels': np.array(LABELS), 'descriptor': np.array(DESCRIPTOR)}


def predict(x, state):
    from joint_graph_experiment import distance
    if x.ndim != 2 or x.shape[1] != SIZE or not np.isfinite(x).all():
        raise ValueError('Invalid image/joint features')
    z = ((x - state['mean']) / state['std']).clip(-12, 12)
    p = np.maximum(np.exp(-distance(z, state['centers'])) @ state['coef'], 0)
    p[p.sum(1) == 0] = 1
    return p / p.sum(1, keepdims=True)


def load_model(path):
    with np.load(path, allow_pickle=False) as z:
        state = {k: z[k] for k in z.files}
    if tuple(state['labels']) != LABELS or str(state['descriptor']) != DESCRIPTOR:
        raise ValueError('Unsupported image/joint checkpoint')
    if state['mean'].shape != (SIZE,) or state['std'].shape != (SIZE,) or np.any(state['std'] <= 0) or state['centers'].ndim != 2 or state['centers'].shape[1] != SIZE or not len(state['centers']) or state['coef'].shape != (len(state['centers']), len(LABELS)):
        raise ValueError('Invalid image/joint model dimensions')
    if any(not np.isfinite(v).all() for k, v in state.items() if k not in ('labels', 'descriptor')):
        raise ValueError('Invalid image/joint model values')
    return state


class Predictor:
    labels = LABELS[:-1]

    def __init__(self):
        self.encoder = Encoder()
        self.state = load_model(ROOT / 'model.npz')
        receipt = json.loads((ROOT / 'model_receipt.json').read_text())
        if sha256(ROOT / 'model.npz') != receipt['sha256']:
            raise ValueError('Image/joint checkpoint changed')
        self.metadata = {'name': 'Eight chords / image + finger relationships', 'labels': list(self.labels),
                         'model_sha256': receipt['sha256'], 'experimental': True}

    def predict_bgr(self, crop):
        p = predict(self.encoder.features(prepare_rgb(crop))[None], self.state)
        return LABELS[int(calls(p)[0])], float(p[0].max())
