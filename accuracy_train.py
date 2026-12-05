"""Nine-chord image classifier trained on many lesson performers (Nov 19 work).

Training frames come from scripts/acc_extract.py (chapter-labelled lesson
videos + MediaPipe fretting-hand box). Each step draws a randomized,
user-like rectangular region around the fretting hand, then applies exactly
the website's aspect-preserving 224-px preprocessing. Model selection uses only
the 27 exposed development holds; the frozen fresh test set is never read here.

Usage:
  python accuracy_train.py --arch convnext_tiny.fb_in22k --epochs 12 --out scratch/acc19/runs/cnx
"""
import argparse
import json
import math
import time
from pathlib import Path
import cv2
import numpy as np
import timm
import torch
from PIL import Image
from accuracy_eval import CHORDS, score
from supervised_model import PREPROCESS

FRAMES = Path('scratch/acc19/frames')
PAD = np.array(PREPROCESS['padding_rgb'], np.uint8)
MEAN = np.array(PREPROCESS['mean'], np.float32)
STD = np.array(PREPROCESS['std'], np.float32)


def fit224(rgb):
    h, w = rgb.shape[:2]
    s = 224 / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    im = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR))
    out = np.empty((224, 224, 3), np.uint8); out[:] = PAD
    l, t = (224 - nw) // 2, (224 - nh) // 2
    out[t:t + nh, l:l + nw] = im
    return out


def to_tensor(batch):
    x = (np.stack(batch).astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(x.transpose(0, 3, 1, 2).copy())


class Frames(torch.utils.data.Dataset):
    def __init__(self, rows, train=True, seed=0):
        self.rows, self.train = rows, train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def crop(self, frame, box, rng):
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
        hw, hh = x1 - x0, y1 - y0
        size = max(hw, hh)
        cw = size * rng.uniform(1.4, 4.0)
        ch = cw * rng.uniform(.45, 1.1)
        cx = (x0 + x1) / 2 + rng.uniform(-.25, .25) * cw
        cy = (y0 + y1) / 2 + rng.uniform(-.25, .25) * ch
        a, b = int(max(0, cx - cw / 2)), int(max(0, cy - ch / 2))
        c, d = int(min(W, cx + cw / 2)), int(min(H, cy + ch / 2))
        if c - a < 16 or d - b < 16:
            a, b, c, d = int(x0), int(y0), int(x1), int(y1)
        return frame[b:d, a:c]

    def __getitem__(self, i):
        r = self.rows[i]
        rng = np.random.default_rng(self.rng.integers(1 << 62)) if self.train else np.random.default_rng(i)
        frame = cv2.imread(str(FRAMES / r['file']))[..., ::-1]
        if self.train:
            crop = self.crop(frame, r['hand_box'], rng)
            h, w = crop.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-10, 10), 1.)
            crop = cv2.warpAffine(np.ascontiguousarray(crop), M, (w, h), borderMode=cv2.BORDER_REFLECT)
            im = fit224(np.ascontiguousarray(crop)).astype(np.float32)
            im = (im - 128) * rng.uniform(.7, 1.3) + 128 + rng.uniform(-25, 25)
            im = im * rng.uniform(.85, 1.15, 3)  # colour cast
            if rng.random() < .2:
                im = im.mean(2, keepdims=True).repeat(3, 2)
            if rng.random() < .5:
                im = im[:, ::-1]
            if rng.random() < .3:
                k = int(rng.choice([3, 5]))
                im = cv2.GaussianBlur(im, (k, k), 0)
            im = im.clip(0, 255).astype(np.uint8)
        else:
            x0, y0, x1, y1 = r['hand_box']; H, W = frame.shape[:2]
            cx, cy, s = (x0 + x1) / 2 * W, (y0 + y1) / 2 * H, max((x1 - x0) * W, (y1 - y0) * H) * 2.5
            im = fit224(np.ascontiguousarray(frame[int(max(0, cy - s / 3)):int(cy + s / 3), int(max(0, cx - s / 2)):int(cx + s / 2)]))
        return (im.astype(np.float32) / 255 - MEAN) / STD, CHORDS.index(r['chord'])


def reviewed_rows(index, review_path='results/accuracy_2026_11_19/crop_review.json'):
    review = json.loads(Path(review_path).read_text())
    drop = {(v, s) for v, s, *_ in review['drop']}
    windows = {(v, s): (a, b) for v, s, a, b in review['keep_window']}
    keep = []
    for r in index:
        if r['video'] in review['drop_video'] or (r['video'], r['segment']) in drop:
            continue
        w = windows.get((r['video'], r['segment']))
        if w and not w[0] <= r['time'] <= w[1]:
            continue
        keep.append(r)
    return keep


def collate(items):
    x = torch.from_numpy(np.stack([i[0] for i in items]).transpose(0, 3, 1, 2).copy())
    return x, torch.tensor([i[1] for i in items])


DEPLOYED = Path('results/eight_chord_teachers_2026_11_09/finetuned.pt')


def make_model(arch, pretrained=True):
    if arch == 'deployed_mobilenetv2':
        # The website's retained MobileNetV2 (model 7). Keep its trained features and its
        # G..Dm classifier rows; add a fresh F row in place of its 'unknown' output.
        from torchvision.models import mobilenet_v2
        model = mobilenet_v2(weights=None)
        model.classifier = torch.nn.Linear(1280, 9)
        if pretrained:
            ck = torch.load(DEPLOYED, map_location='cpu', weights_only=True)
            old = ck['metadata']['labels']
            assert old[:8] == list(CHORDS[:8]) and old[8] == 'unknown'
            state = dict(ck['state_dict'])
            w, b = state.pop('classifier.weight'), state.pop('classifier.bias')
            model.load_state_dict(state, strict=False)
            with torch.no_grad():
                model.classifier.weight[:8] = w[:8]; model.classifier.bias[:8] = b[:8]
                model.classifier.weight[8].normal_(0, .01); model.classifier.bias[8] = b[:8].mean()
        return model
    kw = {'img_size': 224} if 'vit' in arch or 'dinov2' in arch else {}
    return timm.create_model(arch, pretrained=pretrained, num_classes=len(CHORDS), drop_path_rate=.1, **kw)


def predict(model, images, device, tta=False):
    model.eval(); out = []
    with torch.inference_mode():
        for s in range(0, len(images), 64):
            x = to_tensor(list(images[s:s + 64])).to(device)
            p = model(x).softmax(1)
            if tta:
                p = (p + model(x.flip(3)).softmax(1)) / 2
            out.append(p.cpu().numpy())
    return np.concatenate(out)


def sample_weights(rows):
    # equal total weight per chord, and within a chord equal weight per performer
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r['chord'], {}).setdefault(r['performer'], []).append(i)
    w = np.zeros(len(rows))
    for chord, perf in by.items():
        for p, ids in perf.items():
            w[ids] = 1 / (len(perf) * len(ids))
    return w / w.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', default='convnext_tiny.fb_in22k')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--steps', type=int, default=300, help='steps per epoch')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--smoothing', type=float, default=.1)
    ap.add_argument('--exclude', nargs='*', default=[], help='performers held out of training')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in reviewed_rows(json.loads((FRAMES / 'index.json').read_text())) if r['performer'] not in a.exclude]
    dev_rows = json.loads(Path('scratch/dev27_rows.json').read_text())
    with np.load('scratch/dev27.npz') as z:
        dev_images = z['images']
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model = make_model(a.arch).to(device)
    w = sample_weights(rows)
    sampler = torch.utils.data.WeightedRandomSampler(torch.from_numpy(w), a.steps * a.batch, replacement=True)
    loader = torch.utils.data.DataLoader(Frames(rows, True, a.seed), batch_size=a.batch, sampler=sampler,
                                         num_workers=6, collate_fn=collate, persistent_workers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.05)
    total = a.epochs * a.steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 200) * .5 * (1 + math.cos(math.pi * min(1, s / total))))
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=a.smoothing)
    history, best = [], (-1, None)
    t0 = time.time()
    print(f'{len(rows)} frames, {len({r["performer"] for r in rows})} performers, device {device}', flush=True)
    for epoch in range(1, a.epochs + 1):
        model.train(); tot = n = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.); opt.step(); sched.step()
            tot += float(loss) * len(y); n += len(y)
        p = predict(model, dev_images, device)
        r = score(dev_rows, p, CHORDS)
        item = {'epoch': epoch, 'loss': tot / n, 'dev_correct': r['correct'], 'per_class': r['per_class'],
                'per_source': r['per_source'], 'minutes': (time.time() - t0) / 60}
        history.append(item); print(json.dumps(item), flush=True)
        torch.save({'arch': a.arch, 'labels': CHORDS, 'state_dict': model.state_dict(), 'epoch': epoch}, out / 'last.pt')
    (out / 'history.json').write_text(json.dumps({'args': vars(a), 'history': history}, indent=1))


if __name__ == '__main__':
    main()
