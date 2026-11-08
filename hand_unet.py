"""Small, project-local U-Net trained on public pseudo-labelled hand keypoints."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import cv2
import numpy as np
from PIL import Image
from chord_geometry import affine_view, transform_points
from supervised_model import sha256

SIZE, HEAT = 96, 48


def prepare(archive, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    rng = np.random.default_rng(581)
    images, points, manifest, seen = [], [], [], set()
    with zipfile.ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if n.startswith('labels/train/') and n.endswith('.txt'))
        for index in rng.permutation(len(names)):
            name = names[index]
            labels = [np.array([float(v) for v in line.split()]) for line in z.read(name).decode().splitlines() if line.strip()]
            if not labels or any(v.shape != (68,) or not np.isfinite(v).all() or v[0] != 0 for v in labels):
                raise ValueError('Invalid YOLO pose annotation: ' + name)
            label = max(labels, key=lambda v: v[3] * v[4])
            xyv = label[5:].reshape(21, 3).copy()
            if not np.isin(xyv[:, 2], [0, 1, 2]).all():
                raise ValueError('Invalid keypoint visibility')
            image_name = name.replace('labels/', 'images/', 1).replace('.txt', '.jpg')
            rgb = np.array(Image.open(io.BytesIO(z.read(image_name))).convert('RGB'))
            digest = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
            h, w = rgb.shape[:2]
            visible_xy = xyv[xyv[:, 2] > 0, :2] * [w, h]
            if len(visible_xy) < 15:
                continue
            lo, hi = visible_xy.min(0), visible_xy.max(0)
            center = (lo + hi) / 2
            side = float((hi - lo).max()) * 1.4
            if side < 4:
                continue
            scale = (SIZE - 1) / side
            matrix = np.c_[np.eye(2) * scale, (SIZE - 1) / 2 - center * scale]
            crop = cv2.warpAffine(rgb, matrix, (SIZE, SIZE), borderValue=(124, 116, 104))
            crop_digest = hashlib.sha256(crop.tobytes()).hexdigest()
            if digest in seen or crop_digest in seen:
                continue
            seen.update((digest, crop_digest))
            xyv[:, :2] = transform_points(xyv[:, :2] * [w, h], matrix)
            xyv[(xyv[:, :2].min(1) < 0) | (xyv[:, :2].max(1) > SIZE - 1), 2] = 0
            if (xyv[:, 2] > 0).sum() < 15:
                continue
            images.append(crop); points.append(xyv)
            manifest.append({'image': image_name, 'label': name, 'pixels_sha256': digest,
                             'crop_sha256': crop_digest, 'split': 'train' if len(images) <= 4000 else 'valid'})
            if len(images) == 4512:
                break
    if len(images) != 4512:
        raise ValueError('Insufficient distinct training-partition images')
    output.mkdir(parents=True)
    np.savez_compressed(output / 'inputs.npz', images=np.stack(images), points=np.stack(points).astype(np.float32))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (output / 'provenance.json').write_text(json.dumps({'archive_sha256': sha256(archive), 'train': 4000, 'valid': 512,
        'labels': 'MediaPipe-generated pseudo labels; no human accuracy claim', 'official_validation_used': False,
        'crop': 'Visible annotated keypoint bounds, square with 40% padding; oracle ROI, not hand detection',
        'license': 'CC BY-NC-SA 4.0; research use, source attribution in experiment report',
        'inputs_sha256': sha256(output / 'inputs.npz'), 'manifest_sha256': sha256(output / 'manifest.json')}, indent=2) + '\n')
    print('Prepared 4,000 pose training images + 512 internal validation', flush=True)


def network():
    import torch
    from torch import nn
    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b), nn.ReLU(),
                             nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(4, b), nn.ReLU())
    class HandUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e0, self.e1, self.e2 = block(3, 8), block(8, 16), block(16, 32)
            self.bottom, self.d2, self.d1 = block(32, 64), block(96, 32), block(48, 16)
            self.out = nn.Conv2d(16, 21, 1)
            nn.init.constant_(self.out.bias, -3)

        def forward(self, x):
            f = torch.nn.functional
            a = self.e0(x); b = self.e1(f.max_pool2d(a, 2)); c = self.e2(f.max_pool2d(b, 2))
            d = self.bottom(f.max_pool2d(c, 2))
            d = self.d2(torch.cat((f.interpolate(d, size=c.shape[-2:], mode='bilinear', align_corners=False), c), 1))
            return self.out(self.d1(torch.cat((f.interpolate(d, size=b.shape[-2:], mode='bilinear', align_corners=False), b), 1)))
    return HandUNet()


def targets(xyv):
    import torch
    xy = xyv[:, :, :2] * ((HEAT - 1) / (SIZE - 1))
    axis = torch.arange(HEAT, dtype=torch.float32)
    distance = (axis[None, None, None, :] - xy[:, :, 0, None, None]) ** 2 + (axis[None, None, :, None] - xy[:, :, 1, None, None]) ** 2
    return torch.exp(-distance / (2 * 1.3 ** 2)), (xyv[:, :, 2] > 0).float()[:, :, None, None]


def decode(logits):
    a = logits.detach().cpu().numpy()
    ids = a.reshape(len(a), 21, -1).argmax(2)
    return np.stack((ids % HEAT, ids // HEAT), -1).astype(np.float32) * ((SIZE - 1) / (HEAT - 1))


def train(data, output):
    import torch
    from supervised_train import cpu_state, seed_all
    seed_all(581)
    data, output = Path(data), Path(output)
    if output.exists():
        raise FileExistsError(output)
    provenance = json.loads((data / 'provenance.json').read_text())
    if sha256(data / 'inputs.npz') != provenance['inputs_sha256']:
        raise ValueError('Pose inputs changed')
    with np.load(data / 'inputs.npz', allow_pickle=False) as a:
        images, points = a['images'], a['points']
    if images.shape != (4512, SIZE, SIZE, 3) or points.shape != (4512, 21, 3):
        raise ValueError('Unexpected pose input shape')
    model = network(); optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    rng = np.random.default_rng(581); history = []; best = float('inf'); started = time.perf_counter()
    output.mkdir(parents=True)
    for epoch in range(1, 9):
        model.train(); total = 0.
        order = rng.permutation(4000)
        for start in range(0, 4000, 32):
            ids = order[start:start + 32]; xs, ys = [], []
            for i in ids:
                image, matrix = affine_view(images[i], rng.uniform(-18, 18), rng.uniform(.85, 1), rng.uniform(-1, 1, 2))
                y = points[i].copy(); y[:, :2] = transform_points(y[:, :2], matrix)
                xs.append(image); ys.append(y)
            x = torch.from_numpy(np.stack(xs).transpose(0, 3, 1, 2).copy()).float() / 255
            target, mask = targets(torch.from_numpy(np.stack(ys)))
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), target, reduction='none', pos_weight=torch.tensor(30.))
            loss = (loss * mask).sum() / (mask.sum().clamp_min(1) * HEAT * HEAT)
            loss.backward(); optimizer.step(); total += float(loss.detach()) * len(ids)
        entry = {'epoch': epoch, 'loss': total / 4000, 'elapsed_seconds': time.perf_counter() - started}
        if epoch in (4, 8):
            model.eval(); predictions = []
            with torch.inference_mode():
                for start in range(4000, 4512, 32):
                    x = torch.from_numpy(images[start:start + 32].transpose(0, 3, 1, 2).copy()).float() / 255
                    predictions.append(decode(model(x)))
            error = np.linalg.norm(np.concatenate(predictions) - points[4000:, :, :2], axis=2) / (SIZE - 1)
            visible = points[4000:, :, 2] > 0
            entry.update(validation_mean_error=float(error[visible].mean()), validation_pck_10=float((error[visible] <= .1).mean()))
            if entry['validation_mean_error'] < best:
                best = entry['validation_mean_error']
                torch.save({'metadata': {'architecture': 'hand_unet_8_16_32_64', 'size': SIZE, 'heat': HEAT,
                    'selected_epoch': epoch, 'seed': 581, 'data': provenance, 'code_sha256': sha256(__file__),
                    'label_warning': 'MediaPipe pseudo labels; generic hands, not guitar contacts'}, 'state_dict': cpu_state(model)}, output / 'pose.pt')
        history.append(entry)
        (output / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
        print(json.dumps(entry), flush=True)
    (output / 'artifacts.json').write_text(json.dumps({'checkpoint_sha256': sha256(output / 'pose.pt'),
        'seconds': time.perf_counter() - started, 'parameters': sum(p.numel() for p in model.parameters())}, indent=2) + '\n')


class PosePredictor:
    def __init__(self, checkpoint):
        import torch
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if payload['metadata']['architecture'] != 'hand_unet_8_16_32_64' or payload['metadata']['size'] != SIZE:
            raise ValueError('Unsupported pose checkpoint')
        if not all(torch.isfinite(v).all() for v in payload['state_dict'].values()):
            raise ValueError('Nonfinite pose weights')
        self.model = network(); self.model.load_state_dict(payload['state_dict'], strict=True); self.model.eval()
        self.metadata = payload['metadata']

    def predict_rgb(self, rgb):
        import torch
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
            raise ValueError('Expected nonempty RGB image')
        h, w = rgb.shape[:2]
        scale = (SIZE - 1) / max(h - 1, w - 1)
        matrix = np.c_[np.eye(2) * scale, [(SIZE - 1 - (w - 1) * scale) / 2, (SIZE - 1 - (h - 1) * scale) / 2]]
        image = cv2.warpAffine(rgb, matrix, (SIZE, SIZE), borderValue=(124, 116, 104))
        with torch.inference_mode():
            xy = decode(self.model(torch.from_numpy(image.transpose(2, 0, 1).copy()[None]).float() / 255))[0]
        return transform_points(xy, cv2.invertAffineTransform(matrix))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('command', choices=('prepare', 'train')); p.add_argument('--input', required=True); p.add_argument('--output', required=True)
    a = p.parse_args()
    if a.command == 'prepare': prepare(a.input, a.output)
    else: train(a.input, a.output)
