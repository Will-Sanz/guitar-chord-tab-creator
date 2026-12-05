"""Fast nine-chord model: frozen pretrained backbone features + small trained head.

1. Draw K randomized user-like hand crops per reviewed training frame (same
   augmentation as accuracy_train.Frames) and embed them with a frozen backbone.
2. Train a linear/MLP head with chord- and performer-balanced weights.
3. Report the 27 exposed development holds; the fresh test is never read here.
The saved checkpoint (backbone name + head) exports through
scripts/acc_export_onnx.py like any accuracy_train.py checkpoint.

Usage: python accuracy_fast.py --arch vit_small_patch14_dinov2.lvd142m --crops 4 --out scratch/acc19/runs/fast_dino
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import timm
import torch
from accuracy_eval import CHORDS, score
from accuracy_train import FRAMES, Frames, reviewed_rows, sample_weights, to_tensor


def images_only(batch):
    return torch.from_numpy(np.stack([i[0] for i in batch]).transpose(0, 3, 1, 2).copy())


def embed(backbone, batches, device):
    out = []
    with torch.inference_mode():
        for x in batches:
            out.append(backbone(x.to(device)).float().cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', default='vit_small_patch14_dinov2.lvd142m')
    ap.add_argument('--crops', type=int, default=4)
    ap.add_argument('--hidden', type=int, default=0, help='0 = linear head')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--wd', type=float, default=1e-3)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    kw = {'img_size': 224} if 'vit' in a.arch else {}
    backbone = timm.create_model(a.arch, pretrained=True, num_classes=0, **kw).to(device).eval()
    rows = reviewed_rows(json.loads((FRAMES / 'index.json').read_text()))
    t0 = time.time()
    cache = out / 'features.pt'
    if cache.exists():
        feats, labels, weights = torch.load(cache)
    else:
        feats, labels, weights = [], [], []
        w = sample_weights(rows)
        for k in range(a.crops):
            ds = Frames(rows, True, seed=100 + k)
            loader = torch.utils.data.DataLoader(ds, batch_size=64, num_workers=6, shuffle=False,
                                                 collate_fn=images_only)
            feats.append(embed(backbone, loader, device))
            labels.append(torch.tensor([CHORDS.index(r['chord']) for r in rows]))
            weights.append(torch.from_numpy(w).float())
            print(f'crop pass {k + 1}/{a.crops} done, {time.time() - t0:.0f}s', flush=True)
        feats, labels, weights = torch.cat(feats), torch.cat(labels), torch.cat(weights)
        torch.save((feats, labels, weights), cache)
    dev_rows = json.loads(Path('scratch/dev27_rows.json').read_text())
    with np.load('scratch/dev27.npz') as z:
        dev_x = embed(backbone, [to_tensor(list(z['images'][i:i + 64])) for i in range(0, len(z['images']), 64)], device)
    mu, sd = feats.mean(0), feats.std(0) + 1e-6
    dim = feats.shape[1]
    head = (torch.nn.Linear(dim, 9) if not a.hidden else
            torch.nn.Sequential(torch.nn.Linear(dim, a.hidden), torch.nn.GELU(), torch.nn.Dropout(.3), torch.nn.Linear(a.hidden, 9)))
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=a.wd)
    X = (feats - mu) / sd; Xd = (dev_x - mu) / sd
    weights = weights / weights.mean()
    history = []
    for epoch in range(1, a.epochs + 1):
        head.train()
        perm = torch.randperm(len(X))
        for s in range(0, len(X), 256):
            i = perm[s:s + 256]
            xb = X[i] + .1 * torch.randn_like(X[i])
            loss = (torch.nn.functional.cross_entropy(head(xb), labels[i], reduction='none', label_smoothing=.1) * weights[i]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if epoch % 10 == 0 or epoch == a.epochs:
            head.eval()
            with torch.no_grad():
                p = head(Xd).softmax(1).numpy()
            r = score(dev_rows, p, CHORDS)
            history.append({'epoch': epoch, 'loss': float(loss), 'dev_correct': r['correct'], 'per_class': r['per_class'], 'per_source': r['per_source']})
            print(json.dumps(history[-1]), flush=True)
    # fold the standardization into a single module so export sees a plain timm-style classifier
    full = timm.create_model(a.arch, pretrained=True, num_classes=0, **kw).eval()
    model = torch.nn.Sequential()
    model.add_module('backbone', full)
    model.add_module('norm', Standardize(mu, sd))
    model.add_module('head', head.eval())
    torch.save({'kind': 'fast', 'arch': a.arch, 'labels': CHORDS, 'hidden': a.hidden, 'mu': mu, 'sd': sd,
                'head': head.state_dict()}, out / 'head.pt')
    (out / 'history.json').write_text(json.dumps({'args': vars(a), 'frames': len(rows), 'history': history,
                                                  'minutes': (time.time() - t0) / 60}, indent=1))
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


class Standardize(torch.nn.Module):
    def __init__(self, mu, sd):
        super().__init__()
        self.register_buffer('mu', mu); self.register_buffer('sd', sd)

    def forward(self, x):
        return (x - self.mu) / self.sd


if __name__ == '__main__':
    main()
