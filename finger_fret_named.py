"""Experimental identified finger/string markers and coordinate-only chord head."""
import argparse
import itertools
import json
from pathlib import Path
import time

import cv2
import numpy as np

import finger_fret_chords as chords
from chord_geometry import affine_view, transform_points
from finger_fret_pose import heatmaps, letterbox, load_data, masked_loss, network, peaks, point_counts, scores
from supervised_model import sha256

BASE = Path('results/finger_fret_2026_11_08')
ROOT = Path('results/finger_fret_named_2026_11_08')
ARCHITECTURE = 'assignment_unet16_named11_availability10_128_v1'
FINGERS = ('index', 'middle', 'ring', 'little')
CHANNELS = (*FINGERS, 'fret_references', 'low_E', 'A', 'D', 'G', 'B', 'high_E')
HEAD_ARCHITECTURE = 'ordered_finger_board30_softmax4_v1'


def save(name, data, root=ROOT):
    (Path(root) / name).write_text(json.dumps(data, indent=2) + '\n')


def prepare(base_data, raw, output):
    output, raw = Path(output), Path(raw)
    if output.exists():
        raise FileExistsError(output)
    images, old, old_valid, rows, provenance = load_data(base_data)
    if sha256(raw / 'download_manifest.json') != provenance['download_manifest_sha256']:
        raise ValueError('Ordered-label source manifest changed')
    source_files = {r['path']: r['sha256'] for r in json.loads((raw / 'download_manifest.json').read_text())['files']}
    points = np.zeros((len(rows), 11, 20, 2), np.float32); valid = np.zeros((len(rows), 11, 20), bool)
    for i, row in enumerate(rows):
        file = raw / row['image']
        for suffix, count, channels in [('fingers', 4, range(4)), ('strings', 6, range(5, 11))]:
            annotation = file.with_name(file.stem + '_' + suffix + '.csv')
            if sha256(annotation) != source_files[str(annotation.relative_to(raw))]:
                raise ValueError('Ordered source annotation changed')
            p = np.loadtxt(annotation, delimiter=',', ndmin=2)
            if p.shape != (count, 2) or not np.isfinite(p).all() or not np.all((p >= 0).all(1) | (p == -1).all(1)):
                raise ValueError('Invalid ordered annotation')
            for j, c in enumerate(channels):
                extent = np.array(row['crop'][2:]) - row['crop'][:2]
                if (p[j] >= 0).all() and (p[j] < extent).all():
                    q = transform_points([p[j]], row['matrix'])[0]
                    if (q >= 0).all() and (q < 128).all():
                        points[i, c, 0] = q; valid[i, c, 0] = True
        points[i, 4] = old[i, 1]; valid[i, 4] = old_valid[i, 1]
    output.mkdir(parents=True)
    np.savez_compressed(output / 'inputs.npz', images=images, points=points, valid=valid)
    result = {'base': provenance, 'inputs_sha256': sha256(output / 'inputs.npz'), 'channels': list(CHANNELS),
              'warning': 'Finger rows inferred from a provisional 12-photo audit: 10 training and 2 validation photos; no test-score feedback.'}
    (output / 'provenance.json').write_text(json.dumps(result, indent=2) + '\n'); print(json.dumps(result), flush=True)


def load(data, base_data):
    data = Path(data); provenance = json.loads((data / 'provenance.json').read_text())
    _, _, _, rows, base = load_data(base_data)
    if provenance['base'] != base or sha256(data / 'inputs.npz') != provenance['inputs_sha256']:
        raise ValueError('Named marker inputs changed')
    if 'manifest_sha256' in provenance:
        if sha256(data / 'manifest.json') != provenance['manifest_sha256']:
            raise ValueError('Extended manifest changed')
        extended = json.loads((data / 'manifest.json').read_text())
        if extended[:len(rows)] != rows or any(r['split'] not in ('train', 'excluded') for r in extended[len(rows):]):
            raise ValueError('Extended data changed frozen holdout')
        rows = extended
    with np.load(data / 'inputs.npz', allow_pickle=False) as a:
        images, points, valid = a['images'], a['points'], a['valid']
    if points.shape != (len(rows), 11, 20, 2) or valid.shape != (len(rows), 11, 20) or images.shape != (len(rows), 128, 128, 3):
        raise ValueError('Invalid named marker shapes')
    return images, points, valid, rows, provenance


def named_network(initial=None, assignment=None):
    import torch
    from torch import nn
    from finger_fret_pose import FingerFretPredictor

    class NamedUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = FingerFretPredictor(initial).model if initial else network()
            previous = self.backbone.output[0].weight.detach().clone()
            if assignment:
                state = torch.load(assignment, map_location='cpu', weights_only=True)
                supplied = {k: v for k, v in state.items() if not k.startswith('output.')}
                expected = {k: v for k, v in self.backbone.state_dict().items() if not k.startswith('output.')}
                if supplied.keys() != expected.keys() or any(v.shape != expected[k].shape or not torch.isfinite(v).all() for k, v in supplied.items()):
                    raise ValueError('Assignment backbone does not match')
                previous = state['output.0.weight']
                if previous.shape != (21, 16, 3, 3) or not torch.isfinite(previous).all():
                    raise ValueError('Invalid assignment anatomical head')
                self.backbone.load_state_dict(supplied, strict=False)
            self.backbone.output = nn.Identity()
            self.markers = nn.Conv2d(16, 11, 3, padding=1, bias=False)
            self.availability = nn.Linear(16, 10)
            if assignment:
                with torch.no_grad():
                    self.markers.weight[:4].copy_(previous[[8, 12, 16, 20]])
            elif initial:
                with torch.no_grad():
                    self.markers.weight[:4].copy_(previous[0].expand(4, -1, -1, -1))
                    self.markers.weight[4].copy_(previous[1])
                    self.markers.weight[5:].copy_(previous[2].expand(6, -1, -1, -1))

        def forward(self, x):
            features = self.backbone(x)
            return self.markers(features), self.availability(features.mean((2, 3)))
    return NamedUNet()


def target_maps(points, valid):
    import torch
    parts, masks = [], []
    for start, end, count in [(0, 4, 1), (4, 5, 20), (5, 11, 1)]:
        target, mask = heatmaps(points[:, start:end, :count], valid[:, start:end, :count])
        parts.append(target); masks.append(mask)
    return torch.cat(parts, 1), torch.cat(masks, 1)


def single_peak(probability):
    y, x = np.unravel_index(probability.argmax(), probability.shape)
    q = np.log(probability.clip(1e-8))
    offsets = []
    for a, b, c in ((q[y, max(0, x - 1)], q[y, x], q[y, min(127, x + 1)]),
                    (q[max(0, y - 1), x], q[y, x], q[min(127, y + 1), x])):
        curvature = float(a - 2 * b + c)
        offsets.append(float(np.clip(.5 * (a - c) / curvature, -.5, .5)) if curvature < -1e-6 else 0.)
    if x in (0, 127): offsets[0] = 0.
    if y in (0, 127): offsets[1] = 0.
    return np.array([x + offsets[0], y + offsets[1], float(probability[y, x])], np.float32)


def spatial_loss(logits, target, mask):
    import torch
    channels = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10]
    valid = mask[:, channels].flatten(2).amax(2)
    truth = target[:, channels].flatten(2) * mask[:, channels].flatten(2)
    truth = truth / truth.sum(2, keepdim=True).clamp_min(1e-8)
    single = -(truth * logits[:, channels].flatten(2).log_softmax(2)).sum(2)
    return (single * valid).sum() / valid.sum().clamp_min(1) + masked_loss(logits[:, 4:5], target[:, 4:5], mask[:, 4:5])


def marker_maps(model, logits):
    maps = logits.sigmoid()
    if getattr(model, 'spatial_objective', False):
        channels = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10]
        maps[:, channels] = (logits[:, channels].flatten(2).softmax(2).reshape_as(logits[:, channels]) * (2 * np.pi * 1.5 ** 2)).clamp_max(1)
    return maps


def infer(model, images):
    import torch
    model.eval(); maps, availability = [], []
    with torch.inference_mode():
        for start in range(0, len(images), 8):
            x = torch.from_numpy(images[start:start + 8].transpose(0, 3, 1, 2).copy()).float() / 255
            a, b = model(x); maps.append(marker_maps(model, a).numpy()); availability.append(b.sigmoid().numpy())
    maps, availability = np.concatenate(maps), np.concatenate(availability)
    if not np.isfinite(maps).all() or not np.isfinite(availability).all():
        raise ValueError('Nonfinite identified-marker prediction')
    return maps, availability


def decode(maps, availability, thresholds, fret_distance=1):
    output = []
    for m, a in zip(maps, availability):
        points = np.zeros((10, 3), np.float32)
        for c, channel in enumerate([0, 1, 2, 3, 5, 6, 7, 8, 9, 10]):
            points[c] = single_peak(m[channel]); points[c, 2] *= a[c]
        finger_valid = points[:4, 2] >= thresholds[0]; string_valid = points[4:, 2] >= thresholds[2]
        output.append({'fingers': points[:4], 'finger_valid': finger_valid, 'strings': points[4:], 'string_valid': string_valid,
                       'frets': peaks(m[4], thresholds[1], 20, fret_distance)})
    return output


def recover_strings(points, valid):
    points, valid = np.asarray(points, float), np.asarray(valid, bool)
    if points.shape != (6, 2) or valid.shape != (6,) or not np.isfinite(points).all():
        raise ValueError('Invalid identified string references')
    if valid.sum() < 2:
        return None
    index = np.arange(6, dtype=float)
    coefficients = np.linalg.lstsq(np.c_[index[valid], np.ones(valid.sum())], points[valid], rcond=None)[0]
    fitted = np.c_[index, np.ones(6)] @ coefficients
    gap = float(np.linalg.norm(coefficients[0]))
    if gap < 1 or np.max(np.linalg.norm(fitted[valid] - points[valid], axis=1)) > gap * .35:
        return None
    result = points.copy(); result[~valid] = fitted[~valid]
    return result


def features(fingers, finger_valid, frets, strings, string_valid):
    complete = recover_strings(strings, string_valid)
    if complete is None:
        return np.zeros(30, np.float32), False
    xy = chords.relative_points(np.asarray(fingers)[finger_valid], frets, complete)
    if xy is None:
        return np.zeros(30, np.float32), False
    positioned = np.zeros((4, 2)); positioned[finger_valid] = xy
    base = np.c_[positioned, finger_valid].ravel()
    pairs = []
    for a, b in itertools.combinations(range(4), 2):
        both = bool(finger_valid[a] and finger_valid[b])
        pairs.extend([*(positioned[a] - positioned[b] if both else [0, 0]), int(both)])
    return np.r_[base, pairs].astype(np.float32), True


def tables(points, valid, predictions=None, predicted_references=False):
    xs, oks = [], []
    for i, (p, v) in enumerate(zip(points, valid)):
        fingers, fv = p[:4, 0], v[:4, 0]
        frets, strings, sv = p[4, v[4]], p[5:, 0], v[5:, 0]
        if predictions is not None:
            fingers, fv = predictions[i]['fingers'][:, :2], predictions[i]['finger_valid']
            if predicted_references:
                frets, strings, sv = predictions[i]['frets'][:, :2], predictions[i]['strings'][:, :2], predictions[i]['string_valid']
        x, ok = features(fingers, fv, frets, strings, sv)
        xs.append(x); oks.append(ok)
    return np.stack(xs), np.array(oks)


def localization(predictions, points, valid):
    result = {}
    for name, channels, tolerance in [('fingers', range(4), 5), ('strings', range(5, 11), 3)]:
        count = np.zeros(3, int)
        for pred, p, v in zip(predictions, points, valid):
            xy = pred[name][:, :2]; present = pred['finger_valid' if name == 'fingers' else 'string_valid']
            for j, c in enumerate(channels):
                tp = int(present[j] and v[c, 0] and np.linalg.norm(xy[j] - p[c, 0]) <= tolerance)
                count += [tp, int(present[j]) - tp, int(v[c, 0]) - tp]
        result[name] = scores(count)
    count = np.zeros(3, int)
    for pred, p, v in zip(predictions, points, valid):
        count += point_counts(pred['frets'][:, :2], p[4, v[4]], 3)
    result['frets'] = scores(count)
    return result


def calibrate(maps, availability, points, valid):
    thresholds = [.3, .3, .3]; distance = 1
    for group, name in [(0, 'fingers'), (1, 'frets'), (2, 'strings')]:
        candidates = []
        for threshold in (.15, .3, .5, .7):
            for d in ((1, 2, 4) if group == 1 else [distance]):
                t = thresholds.copy(); t[group] = threshold
                metric = localization(decode(maps, availability, t, d), points, valid)[name]
                candidates.append((metric['f1'], metric['precision'], threshold, d))
        _, _, thresholds[group], distance = max(candidates)
    predictions = decode(maps, availability, thresholds, distance)
    return thresholds, distance, localization(predictions, points, valid)


def train(data, base_data, output=ROOT, assignment=None, initial_named=None, mobile_backbone=None, spatial=False):
    import torch
    from supervised_train import cpu_state, seed_all
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if sum(bool(v) for v in (assignment, initial_named, mobile_backbone)) > 1:
        raise ValueError('Choose one localization initialization')
    if (output / 'pose.pt').exists():
        raise FileExistsError('Named checkpoint already exists')
    seed_all(581); torch.set_num_threads(2)
    images, points, valid, rows, provenance = load(data, base_data)
    if spatial and not initial_named: raise ValueError('Spatial refinement needs a frozen named checkpoint')
    refine = initial_named is not None
    if mobile_backbone:
        from finger_fret_mobile import network as mobile_network
        model = mobile_network(mobile_backbone)
    else:
        model = NamedPredictor(initial_named).model if refine else named_network(None if assignment else BASE / 'selected_pose.pt', assignment)
    model.spatial_objective = spatial
    objective = spatial_loss if spatial else masked_loss
    torch.set_num_threads(2)
    if mobile_backbone:
        optimizer = torch.optim.AdamW([{'params': model.encoder.parameters(), 'lr': .0001},
            {'params': [p for n, p in model.named_parameters() if not n.startswith('encoder.')], 'lr': .001}], weight_decay=.0001)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003 if refine else .001, weight_decay=.0001)
    ti = np.array([i for i, r in enumerate(rows) if r['split'] == 'train'])
    vi = np.array([i for i, r in enumerate(rows) if r['split'] == 'valid'])
    source_weights = np.ones(len(rows), np.float32)
    if refine or mobile_backbone:
        sources = np.array([int(not rows[i]['image'].startswith('0/')) for i in ti]); counts = np.bincount(sources, minlength=2)
        if np.any(counts == 0): raise ValueError('Source-balanced refinement needs both source families')
        source_weights[ti] = len(ti) / (2 * counts[sources])
    rng = np.random.default_rng(581); history = []; best = -1.; started = time.perf_counter()
    for epoch in range(1, 11 if refine else 21):
        model.train(); total = 0.
        if mobile_backbone:
            model.encoder.eval()
            for parameter in model.encoder.parameters(): parameter.requires_grad_(epoch > 3)
        order = rng.permutation(ti)
        for start in range(0, len(order), 16):
            ids = order[start:start + 16]; xs, ps = [], []
            for i in ids:
                rgb, matrix = affine_view(images[i], rng.uniform(-15, 15), rng.uniform(.9, 1), rng.uniform(-1, 1, 2))
                xs.append(np.clip(rgb.astype(float) * rng.uniform(.8, 1.2), 0, 255).astype(np.uint8))
                ps.append(transform_points(points[i].reshape(-1, 2), matrix).reshape(points[i].shape))
            x = torch.from_numpy(np.stack(xs).transpose(0, 3, 1, 2).copy()).float() / 255
            target, mask = target_maps(torch.from_numpy(np.stack(ps)).float(), torch.from_numpy(valid[ids]))
            usable = torch.from_numpy(valid[ids][:, [0, 1, 2, 3, 5, 6, 7, 8, 9, 10], 0]).float()
            optimizer.zero_grad(set_to_none=True); logits, present = model(x)
            if refine or mobile_backbone:
                losses = [objective(logits[j:j+1], target[j:j+1], mask[j:j+1]) +
                          .2 * torch.nn.functional.binary_cross_entropy_with_logits(present[j], usable[j]) for j in range(len(ids))]
                loss = (torch.stack(losses) * torch.from_numpy(source_weights[ids])).mean()
            else:
                loss = masked_loss(logits, target, mask) + .2 * torch.nn.functional.binary_cross_entropy_with_logits(present, usable)
            if not torch.isfinite(loss): raise ValueError('Nonfinite identified-marker loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5); optimizer.step()
            total += float(loss.detach()) * len(ids)
        entry = {'epoch': epoch, 'loss': total / len(ti), 'seconds': time.perf_counter() - started}
        if epoch % 5 == 0:
            maps, usable = infer(model, images[vi])
            thresholds, distance, metric = calibrate(maps, usable, points[vi], valid[vi])
            entry.update(validation=metric, thresholds=thresholds, fret_distance=distance)
            score = metric['fingers']['f1'] if refine or mobile_backbone else float(np.mean([v['f1'] for v in metric.values()]))
            if score > best:
                best = score
                from finger_fret_mobile import ARCHITECTURE as MOBILE_ARCHITECTURE
                metadata = {'architecture': MOBILE_ARCHITECTURE if mobile_backbone else ARCHITECTURE, 'channels': list(CHANNELS), 'size': 128, 'selected_epoch': epoch, 'spatial_objective': spatial,
                            'thresholds': thresholds, 'fret_distance': distance, 'validation': metric, 'data': provenance,
                            'initial_pose_sha256': None if assignment or refine or mobile_backbone else sha256(BASE / 'selected_pose.pt'),
                            'assignment_sha256': sha256(assignment) if assignment else None, 'code_sha256': sha256(__file__),
                            'initial_named_sha256': sha256(initial_named) if refine else None,
                            'refinement': '10 epochs, lr .0003, per-image valid-normalized source-balanced loss, finger-F1 selection' if refine else None,
                            'mobile_backbone_sha256': sha256(mobile_backbone) if mobile_backbone else None,
                            'mobile_code_sha256': sha256('finger_fret_mobile.py') if mobile_backbone else None,
                            'seed': 581, 'threads': 2, 'warning': 'Provisional source row identities and usable markers; no verified pad contacts.'}
                torch.save({'metadata': metadata, 'state_dict': cpu_state(model)}, output / 'pose.pt')
        history.append(entry); save('history.json', history, output); print(json.dumps(entry), flush=True)


class NamedPredictor:
    def __init__(self, path):
        import torch
        payload = torch.load(path, map_location='cpu', weights_only=True); meta, state = payload['metadata'], payload['state_dict']
        from finger_fret_mobile import ARCHITECTURE as MOBILE_ARCHITECTURE
        if meta.get('architecture') not in (ARCHITECTURE, MOBILE_ARCHITECTURE) or meta.get('channels') != list(CHANNELS) or meta.get('size') != 128:
            raise ValueError('Unsupported named-marker checkpoint')
        if len(meta.get('thresholds', [])) != 3 or not all(np.isfinite(v) and 0 <= v <= 1 for v in meta['thresholds']):
            raise ValueError('Invalid named-marker thresholds')
        if meta.get('fret_distance') not in (1, 2, 4) or not all(isinstance(v, torch.Tensor) and torch.isfinite(v).all() for v in state.values()):
            raise ValueError('Invalid named-marker parameters')
        if meta['architecture'] == MOBILE_ARCHITECTURE:
            from finger_fret_mobile import network as mobile_network
            self.model = mobile_network()
        else:
            self.model = named_network()
        self.model.load_state_dict(state, strict=True); self.model.spatial_objective = bool(meta.get('spatial_objective', False)); self.model.eval(); self.metadata = meta

    def predict_rgb(self, rgb):
        canvas, matrix = letterbox(rgb); maps, availability = infer(self.model, canvas[None])
        result = decode(maps, availability, self.metadata['thresholds'], self.metadata['fret_distance'])[0]
        inverse = cv2.invertAffineTransform(matrix)
        for name in ('fingers', 'strings', 'frets'):
            result[name][:, :2] = transform_points(result[name][:, :2], inverse)
        xy = result['frets'][:, :2]
        result['frets'] = result['frets'][(xy >= 0).all(1) & (xy < rgb.shape[1::-1]).all(1)]
        for name, mask in [('fingers', 'finger_valid'), ('strings', 'string_valid')]:
            xy = result[name][:, :2]
            result[mask] &= (xy >= 0).all(1) & (xy < rgb.shape[1::-1]).all(1)
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'train'))
    parser.add_argument('--data', default='scratch/finger_fret_20261108/prepared_named')
    parser.add_argument('--base-data', default='scratch/finger_fret_20261108/prepared')
    parser.add_argument('--raw', default='scratch/finger_fret_20261108/albert_data')
    parser.add_argument('--output', default=str(ROOT))
    parser.add_argument('--assignment')
    parser.add_argument('--initial-named', help='Use the fixed 10-epoch source-balanced, finger-focused refinement preset')
    parser.add_argument('--mobile-backbone', help='Use the fixed pretrained spatial-encoder U-Net experiment preset')
    parser.add_argument('--spatial', action='store_true', help='Fixed single-location cross-entropy refinement of a named model')
    args = parser.parse_args()
    if args.command == 'prepare': prepare(args.base_data, args.raw, args.data)
    else: train(args.data, args.base_data, args.output, args.assignment, args.initial_named, args.mobile_backbone, args.spatial)
