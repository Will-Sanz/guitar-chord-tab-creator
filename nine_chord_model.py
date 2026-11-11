"""Retained eight-chord MobileNet with a validation-selected F-only route."""
import json
from pathlib import Path
import numpy as np
import torch
from eight_chord_neural import load_checkpoint
from supervised_model import sha256

ROOT = Path('results/ta_edges_2026_11_11')
LABELS = ('G', 'C', 'D', 'A', 'E', 'Em', 'Am', 'Dm', 'F', 'unknown')


class NineChordModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        freeze = json.loads((ROOT / 'nine_f_route/freeze.json').read_text())
        base = Path('results/eight_chord_teachers_2026_11_09/finetuned.pt')
        detector = ROOT / 'nine/model7_features.npz'
        if sha256(base) != freeze['baseline_sha256'] or sha256(detector) != freeze['f_detector_sha256']:
            raise ValueError('Nine-chord assets changed')
        self.base, _ = load_checkpoint(base)
        self.threshold = float(freeze['selected']['threshold'])
        with np.load(detector, allow_pickle=False) as z:
            if tuple(z['labels']) != LABELS or np.any(z['std'] <= 0):
                raise ValueError('Invalid F detector')
            for key in ('mean', 'std', 'centers', 'coef'):
                value = torch.from_numpy(z[key].astype(np.float32))
                if not torch.isfinite(value).all():
                    raise ValueError('Nonfinite F detector')
                self.register_buffer(key, value)
        self.register_buffer('center_norm', self.centers.square().sum(1)[None])
        self.eval()

    def forward(self, x):
        features = self.base.features(x).mean((2, 3))
        logits = self.base.classifier(features)
        z = ((features - self.mean) / self.std).clamp(-12, 12)
        distance = (z.square().sum(1, keepdim=True) + self.center_norm - 2 * z @ self.centers.T).clamp(min=0) / self.centers.shape[1]
        scores = (torch.exp(-distance) @ self.coef).clamp(min=0)
        p = scores / scores.sum(1, keepdim=True).clamp(min=1e-12)
        use = ((p.argmax(1) == 8) & (p[:, 8] >= self.threshold))[:, None]
        ordinary = torch.cat([logits[:, :8], torch.full_like(logits[:, :1], -100), logits[:, 8:]], dim=1)
        # F routing is categorical, matching the existing rescue pattern; not calibrated confidence.
        routed = torch.full_like(ordinary, -20)
        routed[:, 8] = 20
        return torch.where(use, routed, ordinary)
