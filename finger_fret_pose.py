"""Assignment-style U-Net for public, unordered guitar landmark annotations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from chord_geometry import affine_view, transform_points
from supervised_model import sha256

SIZE = 128
CHANNELS = ('fingers', 'frets', 'strings')
LIMITS = (4, 20, 6)
MAX_POINTS = max(LIMITS)
TOLERANCES = (5, 3, 3)
ARCHITECTURE = 'assignment_unet16_guitar_union3_128_v1'
ARCHITECTURE_256 = 'assignment_unet16_guitar_union3_256_v1'


def letterbox(rgb, size=SIZE):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise ValueError('Expected nonempty uint8 RGB image')
    if type(size) is not int or size not in (128, 256):
        raise ValueError('Supported model sizes are 128 and 256')
    h, w = rgb.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - nw) // 2, (size - nh) // 2
    result = np.full((size, size, 3), (124, 116, 104), np.uint8)
    result[top:top + nh, left:left + nw] = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR))
    return result, np.array([[nw / w, 0, left], [0, nh / h, top]], np.float32)


def read_points(path):
    p = np.loadtxt(path, delimiter=',', ndmin=2)
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise ValueError('Invalid annotation: ' + str(path))
    if not np.all((p >= 0).all(1) | (p == -1).all(1)):
        raise ValueError('Invalid missing-point sentinel: ' + str(path))
    return p[(p >= 0).all(1)].astype(np.float32)


def prepare(raw, labels_path, scene_path, output):
    raw, output = Path(raw), Path(output)
    if output.exists():
        raise FileExistsError(output)
    source = json.loads((raw / 'download_manifest.json').read_text())
    for f in source['files']:
        if 'error' in f or sha256(raw / f['path']) != f['sha256']:
            raise ValueError('Download manifest mismatch')
    labels = {str(i): [] for i in range(3)}
    for row in json.loads(Path(labels_path).read_text()):
        v = list(row.values())
        if len(v) == 2 and str(v[0]) in labels:
            labels[str(v[0])].append(str(v[1]))
    files = sorted(raw.glob('*/*.jpg'), key=lambda p: (p.parent.name, int(p.stem[5:])))
    keys = [str(f.relative_to(raw)) for f in files]
    parents = list(range(len(files)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]; i = parents[i]
        return i

    def join(a, b):
        a, b = find(a), find(b)
        parents[max(a, b)] = min(a, b)

    hashes = []
    for f in files:
        g = np.asarray(Image.open(f).convert('L').resize((9, 8)))
        hashes.append(np.packbits(g[:, 1:] > g[:, :-1]).tobytes())
    for ids in json.loads(Path(scene_path).read_text()):
        indices = [keys.index(f'0/image{i}.jpg') for i in ids]
        for i in indices[1:]:
            join(indices[0], i)
    nikon = [i for i, f in enumerate(files) if f.parent.name != '0']
    for i in nikon[1:]:
        join(nikon[0], i)
    for i in range(len(files)):
        for j in range(i):
            if sum(int(v).bit_count() for v in bytes(a ^ b for a, b in zip(hashes[i], hashes[j]))) <= 10:
                join(i, j)
    groups = {i: [j for j in range(len(files)) if find(j) == i] for i in set(map(find, range(len(files))))}
    split = {}
    for group, ids in groups.items():
        identity = '|'.join(keys[i] for i in ids)
        bucket = int(hashlib.sha256(('581:' + identity).encode()).hexdigest()[:8], 16) % 100
        name = 'train' if any(files[i].parent.name != '0' for i in ids) else 'test' if bucket < 20 else 'valid' if bucket < 40 else 'train'
        for i in ids:
            split[i] = name
    images, points, masks, manifest = [], [], [], []
    for i, f in enumerate(files):
        rgb = np.asarray(Image.open(f).convert('RGB'))
        channels = [read_points(f.with_name(f.stem + '_' + channel + '.csv')) for channel in CHANNELS]
        if any(len(p) > limit for p, limit in zip(channels, LIMITS)):
            raise ValueError('Unexpected annotation count: ' + str(f))
        original_hw = rgb.shape[:2]
        if f.parent.name != '0':
            box = read_points(f.with_name(f.stem + '_hand.csv'))
            if box.shape != (2, 2):
                raise ValueError('Expected hand bounding box')
            x0, y0 = box[0].astype(int); x1, y1 = box[1].astype(int)
            if not 0 <= x0 < x1 <= rgb.shape[1] or not 0 <= y0 < y1 <= rgb.shape[0]:
                raise ValueError('Hand box outside photo')
            rgb = rgb[y0:y1, x0:x1]
            # Source coordinates are already relative to the supplied Nikon hand box.
            crop = [int(x0), int(y0), int(x1), int(y1)]
        else:
            crop = [0, 0, rgb.shape[1], rgb.shape[0]]
        canvas, matrix = letterbox(rgb)
        target = np.zeros((3, MAX_POINTS, 2), np.float32); valid = np.zeros((3, MAX_POINTS), bool)
        outside = []
        for c, p in enumerate(channels):
            inside = (p >= 0).all(1) & (p < rgb.shape[1::-1]).all(1)
            outside.append(int((~inside).sum()))
            p = transform_points(p[inside], matrix)
            target[c, :len(p)] = p; valid[c, :len(p)] = True
        number = int(f.stem[5:])
        chord = labels[f.parent.name][number - 1] if number <= len(labels[f.parent.name]) else None
        images.append(canvas); points.append(target); masks.append(valid)
        manifest.append({'image': keys[i], 'split': split[i], 'scene_group': str(find(i)), 'chord': chord,
                         'crop': crop, 'original_hw': list(original_hw), 'matrix': matrix.tolist(),
                         'outside_annotation_count': outside, 'image_sha256': sha256(f)})
    if any(not any(r['split'] == s for r in manifest) for s in ('train', 'valid', 'test')):
        raise ValueError('Empty partition')
    output.mkdir(parents=True)
    np.savez_compressed(output / 'inputs.npz', images=np.stack(images), points=np.stack(points), valid=np.stack(masks))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    provenance = {'source': source['source'], 'revision': source['revision'], 'download_manifest_sha256': sha256(raw / 'download_manifest.json'),
                  'labels_sha256': sha256(labels_path), 'scenes_sha256': sha256(scene_path),
                  'inputs_sha256': sha256(output / 'inputs.npz'), 'manifest_sha256': sha256(output / 'manifest.json'),
                  'partitions': dict(Counter(r['split'] for r in manifest)), 'groups': len(groups),
                  'warning': 'Assisted hand ROI; scene-grouped photos, unknown person IDs; visible markers are not contact labels.'}
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(provenance), flush=True)


def network():
    import torch
    from torch import nn

    class ConvBlock(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.conv_block = nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                                            nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())

        def forward(self, x):
            return self.conv_block(x)

    class GuitarUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc1, self.enc2, self.enc3 = ConvBlock(3, 16), ConvBlock(16, 32), ConvBlock(32, 64)
            self.bottleneck = ConvBlock(64, 128)
            self.dec3, self.dec2, self.dec1 = ConvBlock(192, 64), ConvBlock(96, 32), ConvBlock(48, 16)
            self.output = nn.Sequential(nn.Conv2d(16, 3, 3, padding=1, bias=False))

        def forward(self, x):
            f = torch.nn.functional
            a = self.enc1(x); b = self.enc2(f.max_pool2d(a, 2)); c = self.enc3(f.max_pool2d(b, 2))
            d = self.bottleneck(f.max_pool2d(c, 2))
            d = self.dec3(torch.cat((f.interpolate(d, size=c.shape[-2:], mode='bilinear', align_corners=False), c), 1))
            d = self.dec2(torch.cat((f.interpolate(d, size=b.shape[-2:], mode='bilinear', align_corners=False), b), 1))
            return self.output(self.dec1(torch.cat((f.interpolate(d, size=a.shape[-2:], mode='bilinear', align_corners=False), a), 1)))
    return GuitarUNet()


def heatmaps(points, valid, size=SIZE, sigma=1.5):
    import torch
    keep = valid.any(dim=(0, 1))
    if not keep.any():
        return points.new_zeros((*points.shape[:2], size, size)), points.new_zeros((*points.shape[:2], 1, 1))
    points, valid = points[:, :, keep], valid[:, :, keep]
    axis = torch.arange(size, device=points.device, dtype=torch.float32)
    d = (axis[None, None, None, None, :] - points[..., 0, None, None]) ** 2
    d = d + (axis[None, None, None, :, None] - points[..., 1, None, None]) ** 2
    maps = (torch.exp(-d / (2 * sigma ** 2)) * valid[..., None, None]).amax(2)
    return maps, valid.any(2).float()[..., None, None]


def masked_loss(logits, target, mask):
    import torch
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction='none', pos_weight=logits.new_tensor(20.))
    prob = logits.sigmoid()
    dice = 1 - (2 * (prob * target).sum((-2, -1)) + 1) / (prob.sum((-2, -1)) + target.sum((-2, -1)) + 1)
    return (bce * mask).sum() / (mask.sum().clamp_min(1) * logits.shape[-2] * logits.shape[-1]) + (dice * mask[..., 0, 0]).sum() / mask.sum().clamp_min(1)


def peaks(prob, threshold, limit, min_distance=4):
    if (prob.shape not in ((128, 128), (256, 256)) or not np.isfinite(prob).all() or not 0 <= threshold <= 1
            or type(min_distance) is not int or not 1 <= min_distance <= 8 or type(limit) is not int or limit < 1):
        raise ValueError('Invalid probability map or threshold')
    width = 3 if min_distance < 2 else 5
    local = (prob == cv2.dilate(prob, np.ones((width, width), np.uint8))) & (prob >= threshold)
    ys, xs = np.nonzero(local)
    order = np.argsort(-prob[ys, xs], kind='stable')
    result = []
    for j in order:
        x, y = int(xs[j]), int(ys[j])
        if all((x - p[0]) ** 2 + (y - p[1]) ** 2 > min_distance ** 2 for p in result):
            result.append([x, y, float(prob[y, x])])
        if len(result) == limit:
            break
    return np.asarray(result, np.float32).reshape(-1, 3)


def point_counts(prediction, reference, tolerance):
    from scipy.optimize import linear_sum_assignment
    prediction, reference = np.asarray(prediction).reshape(-1, 2), np.asarray(reference).reshape(-1, 2)
    if not len(prediction) or not len(reference):
        return [0, len(prediction), len(reference)]
    distance = np.linalg.norm(prediction[:, None] - reference[None], axis=2)
    a, b = linear_sum_assignment(np.where(distance <= tolerance, distance, 1e6))
    tp = int((distance[a, b] <= tolerance).sum())
    return [tp, len(prediction) - tp, len(reference) - tp]


def scores(counts):
    tp, fp, fn = map(int, counts)
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': tp / max(tp + fp, 1),
            'recall': tp / max(tp + fn, 1), 'f1': 2 * tp / max(2 * tp + fp + fn, 1)}


def evaluate(maps, points, valid, thresholds=None):
    output, chosen = {}, []
    for c, name in enumerate(CHANNELS):
        choices = []
        for threshold in ((.15, .3, .5, .7) if thresholds is None else [thresholds[c]]):
            count = np.zeros(3, int)
            for m, p, v in zip(maps[:, c], points[:, c], valid[:, c]):
                if v.any():
                    count += point_counts(peaks(m, threshold, LIMITS[c])[:, :2], p[v], TOLERANCES[c])
            choices.append((scores(count)['f1'], threshold, scores(count)))
        _, threshold, score = max(choices, key=lambda v: (v[0], v[1]))
        chosen.append(threshold); output[name] = score
    return output, chosen


def infer_maps(model, images, batch_size=16):
    import torch
    model.eval(); output = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            x = torch.from_numpy(images[start:start + batch_size].transpose(0, 3, 1, 2).copy()).float() / 255
            output.append(model(x).sigmoid().cpu().numpy())
    return np.concatenate(output)


def load_data(data):
    data = Path(data)
    provenance = json.loads((data / 'provenance.json').read_text())
    for name, key in (('inputs.npz', 'inputs_sha256'), ('manifest.json', 'manifest_sha256')):
        if sha256(data / name) != provenance[key]:
            raise ValueError('Prepared data changed')
    with np.load(data / 'inputs.npz', allow_pickle=False) as a:
        images, points, valid = a['images'], a['points'], a['valid']
    rows = json.loads((data / 'manifest.json').read_text())
    if images.shape != (len(rows), SIZE, SIZE, 3) or points.shape != (len(rows), 3, MAX_POINTS, 2) or valid.shape != (len(rows), 3, MAX_POINTS):
        raise ValueError('Prepared shapes changed')
    return images, points, valid, rows, provenance


def train(data, output, assignment=None):
    import torch
    from supervised_train import cpu_state, seed_all
    torch.set_num_threads(4); seed_all(581)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    images, points, valid, rows, provenance = load_data(data)
    train_ids = np.array([i for i, r in enumerate(rows) if r['split'] == 'train'])
    val_ids = np.array([i for i, r in enumerate(rows) if r['split'] == 'valid'])
    model = network()
    if assignment:
        state = torch.load(assignment, map_location='cpu', weights_only=True)
        expected = {k: v for k, v in model.state_dict().items() if not k.startswith('output.')}
        supplied = {k: v for k, v in state.items() if not k.startswith('output.')}
        if supplied.keys() != expected.keys() or any(v.shape != expected[k].shape or not torch.isfinite(v).all() for k, v in supplied.items()):
            raise ValueError('Assignment architecture/weights do not match')
        model.load_state_dict(supplied, strict=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    rng = np.random.default_rng(581); history = []; best = -1; started = time.perf_counter()
    output.mkdir(parents=True)
    for epoch in range(1, 41):
        model.train(); total = 0.
        for start in range(0, len(train_ids), 16):
            if start == 0:
                order = rng.permutation(train_ids)
            ids = order[start:start + 16]; xs, ps = [], []
            for i in ids:
                rgb, matrix = affine_view(images[i], rng.uniform(-15, 15), rng.uniform(.9, 1), rng.uniform(-1, 1, 2))
                rgb = np.clip(rgb.astype(float) * rng.uniform(.8, 1.2), 0, 255).astype(np.uint8)
                p = transform_points(points[i].reshape(-1, 2), matrix).reshape(3, MAX_POINTS, 2)
                xs.append(rgb); ps.append(p)
            x = torch.from_numpy(np.stack(xs).transpose(0, 3, 1, 2).copy()).float() / 255
            target, mask = heatmaps(torch.from_numpy(np.stack(ps)).float(), torch.from_numpy(valid[ids]))
            optimizer.zero_grad(set_to_none=True)
            loss = masked_loss(model(x), target, mask)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5); optimizer.step()
            total += float(loss.detach()) * len(ids)
        entry = {'epoch': epoch, 'loss': total / len(train_ids), 'seconds': time.perf_counter() - started}
        if epoch % 5 == 0:
            metric, thresholds = evaluate(infer_maps(model, images[val_ids]), points[val_ids], valid[val_ids])
            entry['validation'] = metric; entry['thresholds'] = thresholds
            score = float(np.mean([v['f1'] for v in metric.values()]))
            if score > best:
                best = score
                metadata = {'architecture': ARCHITECTURE, 'channels': list(CHANNELS), 'size': SIZE, 'selected_epoch': epoch,
                            'thresholds': thresholds, 'validation': metric, 'seed': 581, 'data': provenance,
                            'assignment_sha256': sha256(assignment) if assignment else None, 'code_sha256': sha256(__file__),
                            'warning': 'Visible marker localization, not contact/pressure classification; assisted hand ROI.'}
                torch.save({'metadata': metadata, 'state_dict': cpu_state(model)}, output / 'pose.pt')
        history.append(entry)
        (output / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
        print(json.dumps(entry), flush=True)


class FingerFretPredictor:
    def __init__(self, checkpoint):
        import torch
        torch.set_num_threads(4)
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        meta, state = payload['metadata'], payload['state_dict']
        sizes = {ARCHITECTURE: 128, ARCHITECTURE_256: 256}
        if meta.get('architecture') not in sizes or meta.get('size') != sizes[meta['architecture']] or meta.get('channels') != list(CHANNELS):
            raise ValueError('Unsupported geometry checkpoint')
        if len(meta.get('thresholds', [])) != 3 or not all(np.isfinite(v) and 0 <= v <= 1 for v in meta['thresholds']):
            raise ValueError('Invalid peak thresholds')
        distances = meta.get('peak_distances', [4, 4, 4])
        if len(distances) != 3 or not all(type(v) is int and 1 <= v <= 8 for v in distances):
            raise ValueError('Invalid peak separation')
        if not all(isinstance(v, torch.Tensor) and torch.isfinite(v).all() for v in state.values()):
            raise ValueError('Nonfinite geometry checkpoint')
        self.model = network(); self.model.load_state_dict(state, strict=True); self.model.eval(); self.metadata = meta

    def predict_rgb(self, rgb):
        canvas, matrix = letterbox(rgb, self.metadata['size'])
        maps = infer_maps(self.model, canvas[None])[0]
        inverse = cv2.invertAffineTransform(matrix)
        result = {}
        for c, name in enumerate(CHANNELS):
            p = peaks(maps[c], self.metadata['thresholds'][c], LIMITS[c], self.metadata.get('peak_distances', [4, 4, 4])[c])
            if len(p):
                p[:, :2] = transform_points(p[:, :2], inverse)
                p = p[(p[:, :2] >= 0).all(1) & (p[:, :2] < rgb.shape[1::-1]).all(1)]
            result[name] = p
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    for name in ('raw', 'labels', 'scenes', 'output'):
        p.add_argument('--' + name, required=True)
    p = sub.add_parser('train'); p.add_argument('--data', required=True); p.add_argument('--output', required=True); p.add_argument('--assignment')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.raw, args.labels, args.scenes, args.output)
    else:
        train(args.data, args.output, args.assignment)


if __name__ == '__main__':
    main()
