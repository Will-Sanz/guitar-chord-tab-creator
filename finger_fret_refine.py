"""256px localization refinement, with metrics in the frozen 128px frame."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
from PIL import Image

import finger_fret_chords as chords
from chord_geometry import affine_view, transform_points
from finger_fret_pose import (ARCHITECTURE_256, CHANNELS, LIMITS, TOLERANCES, FingerFretPredictor,
                              heatmaps, infer_maps, letterbox, load_data, masked_loss, peaks, point_counts, scores)
from supervised_model import sha256

BASE = Path('results/finger_fret_2026_11_08')
ROOT = Path('results/finger_fret_refine_2026_11_08')
spec = importlib.util.spec_from_file_location('geometry_pilot_scoring', BASE / 'run.py')
pilot = importlib.util.module_from_spec(spec); spec.loader.exec_module(pilot)


def save(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2) + '\n')


def prepare(base_data, raw, output):
    output, raw = Path(output), Path(raw)
    if output.exists():
        raise FileExistsError(output)
    _, points, valid, rows, base = load_data(base_data)
    images, targets, transforms = [], [], []
    for p, row in zip(points, rows):
        path = raw / row['image']
        if sha256(path) != row['image_sha256']:
            raise ValueError('Original photo changed')
        rgb = np.asarray(Image.open(path).convert('RGB'))
        x0, y0, x1, y1 = row['crop']
        canvas, matrix = letterbox(rgb[y0:y1, x0:x1], 256)
        old = np.r_[np.asarray(row['matrix']), [[0, 0, 1]]]
        new = np.r_[matrix, [[0, 0, 1]]]
        target = transform_points(p.reshape(-1, 2), (new @ np.linalg.inv(old))[:2]).reshape(p.shape)
        images.append(canvas); targets.append(target); transforms.append((old @ np.linalg.inv(new))[:2])
    output.mkdir(parents=True)
    np.savez_compressed(output / 'inputs.npz', images=np.stack(images), points=np.stack(targets).astype(np.float32),
                        valid=valid, to_base=np.stack(transforms).astype(np.float32))
    provenance = {'base': base, 'size': 256, 'inputs_sha256': sha256(output / 'inputs.npz'),
                  'warning': 'Identical originals, scene groups, source crops and partitions; only image resolution changes.'}
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(provenance), flush=True)


def load(data, base_data):
    data = Path(data); provenance = json.loads((data / 'provenance.json').read_text())
    _, base_points, valid, rows, base = load_data(base_data)
    if provenance['base'] != base or sha256(data / 'inputs.npz') != provenance['inputs_sha256']:
        raise ValueError('Refinement data changed')
    with np.load(data / 'inputs.npz', allow_pickle=False) as a:
        images, points, refined_valid, transforms = a['images'], a['points'], a['valid'], a['to_base']
    if images.shape != (len(rows), 256, 256, 3) or points.shape != base_points.shape or not np.array_equal(refined_valid, valid):
        raise ValueError('Invalid refinement shapes or changed annotation masks')
    for p, q, matrix, mask in zip(points, base_points, transforms, valid):
        restored = transform_points(p.reshape(-1, 2), matrix).reshape(p.shape)
        if not np.allclose(restored[mask], q[mask], atol=2e-4):
            raise ValueError('Coordinate transform failed its round-trip check')
    return images, points, valid, transforms, base_points, rows, provenance


def extract(maps, thresholds, distances, transforms):
    return [[transform_points(peaks(m[c], thresholds[c], LIMITS[c], distances[c])[:, :2], matrix)
             for c in range(3)] for m, matrix in zip(maps, transforms)]


def calibrate(maps, reference, valid, transforms):
    thresholds, distances, metrics = [], [], {}
    for c, name in enumerate(CHANNELS):
        choices = []
        for distance in (2, 4, 8):
            for threshold in (.15, .3, .5, .7):
                count = np.zeros(3, int)
                for m, p, mask, matrix in zip(maps[:, c], reference, valid, transforms):
                    tolerance = TOLERANCES[c]
                    if c == 0:
                        if mask[2].sum() != 6:
                            continue
                        tolerance = float(np.median(np.linalg.norm(np.diff(p[2, mask[2]], axis=0), axis=1))) / 4
                    q = transform_points(peaks(m, threshold, LIMITS[c], distance)[:, :2], matrix)
                    count += point_counts(q, p[c, mask[c]], tolerance)
                metric = scores(count)
                choices.append((metric['f1'], metric['precision'], threshold, distance, metric))
        _, _, threshold, distance, metric = max(choices, key=lambda v: v[:4])
        thresholds.append(threshold); distances.append(distance); metrics[name] = metric
    return thresholds, distances, metrics


def train(data, base_data):
    import torch
    from supervised_train import cpu_state, seed_all
    if (ROOT / 'selected_pose.pt').exists():
        raise FileExistsError('Refinement checkpoint exists')
    seed_all(581); torch.set_num_threads(4)
    images, points, valid, transforms, reference, rows, provenance = load(data, base_data)
    model = FingerFretPredictor(BASE / 'selected_pose.pt').model
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    ti = np.array([i for i, row in enumerate(rows) if row['split'] == 'train'])
    vi = np.array([i for i, row in enumerate(rows) if row['split'] == 'valid'])
    rng = np.random.default_rng(581); history = []; best = -1.; started = time.perf_counter()
    for epoch in range(1, 21):
        model.train(); total = 0.; order = rng.permutation(ti)
        for start in range(0, len(order), 16):
            ids = order[start:start + 16]; xs, ps = [], []
            for i in ids:
                rgb, matrix = affine_view(images[i], rng.uniform(-15, 15), rng.uniform(.9, 1), rng.uniform(-1, 1, 2))
                xs.append(np.clip(rgb.astype(float) * rng.uniform(.8, 1.2), 0, 255).astype(np.uint8))
                ps.append(transform_points(points[i].reshape(-1, 2), matrix).reshape(points[i].shape))
            optimizer.zero_grad(set_to_none=True)
            for micro in range(0, len(ids), 4):
                count = min(4, len(ids) - micro)
                x = torch.from_numpy(np.stack(xs[micro:micro + count]).transpose(0, 3, 1, 2).copy()).float() / 255
                target, mask = heatmaps(torch.from_numpy(np.stack(ps[micro:micro + count])).float(),
                                       torch.from_numpy(valid[ids[micro:micro + count]]), size=256, sigma=2.)
                loss = masked_loss(model(x), target, mask)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite refinement loss')
                (loss * count / len(ids)).backward(); total += float(loss.detach()) * count
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5); optimizer.step()
        entry = {'epoch': epoch, 'loss': total / len(ti), 'seconds': time.perf_counter() - started}
        if epoch % 5 == 0:
            maps = infer_maps(model, images[vi], batch_size=4)
            thresholds, distances, metric = calibrate(maps, reference[vi], valid[vi], transforms[vi])
            predictions = extract(maps, thresholds, distances, transforms[vi])
            entry.update(selection_validation=metric, validation=pilot.pose_scores(predictions, reference[vi], valid[vi]),
                         thresholds=thresholds, peak_distances=distances)
            score = float(np.mean([v['f1'] for v in metric.values()]))
            if score > best:
                best = score
                metadata = {'architecture': ARCHITECTURE_256, 'channels': list(CHANNELS), 'size': 256,
                            'selected_epoch': epoch, 'thresholds': thresholds, 'peak_distances': distances,
                            'selection_validation': metric, 'validation': entry['validation'], 'data': provenance,
                            'initial_checkpoint_sha256': sha256(BASE / 'selected_pose.pt'), 'code_sha256': sha256(__file__),
                            'pose_helpers_sha256': sha256('finger_fret_pose.py'), 'seed': 581,
                            'warning': 'Visible-marker refinement, not verified finger-pad contacts. No new source images or test feedback.'}
                torch.save({'metadata': metadata, 'state_dict': cpu_state(model)}, ROOT / 'selected_pose.pt')
        history.append(entry); save('history.json', history); print(json.dumps(entry), flush=True)
    shutil.copyfile(BASE / 'geometry_chords.npz', ROOT / 'geometry_chords.npz')
    predictor = FingerFretPredictor(ROOT / 'selected_pose.pt')
    save('selection.json', {'pose_sha256': sha256(ROOT / 'selected_pose.pt'), 'head_sha256': sha256(ROOT / 'geometry_chords.npz'),
                            'selected_epoch': predictor.metadata['selected_epoch'], 'validation': predictor.metadata['validation'],
                            'test_scores_inspected_during_selection': False, 'code_sha256': sha256(__file__)})


def score(data, base_data, work):
    if (ROOT / 'test_results.json').exists():
        raise FileExistsError('Refinement test already scored')
    frozen = json.loads((ROOT / 'selection.json').read_text())
    if sha256(ROOT / 'selected_pose.pt') != frozen['pose_sha256'] or sha256(ROOT / 'geometry_chords.npz') != frozen['head_sha256']:
        raise ValueError('Refinement selection changed')
    images, _, valid, transforms, reference, rows, _ = load(data, base_data)
    ids = np.array([i for i, r in enumerate(rows) if r['split'] == 'test'])
    predictor = FingerFretPredictor(ROOT / 'selected_pose.pt')
    maps = infer_maps(predictor.model, images[ids], batch_size=4)
    predicted = extract(maps, predictor.metadata['thresholds'], predictor.metadata['peak_distances'], transforms[ids])
    state, _ = chords.load(ROOT / 'geometry_chords.npz')
    truth = [chords.LABELS.index(rows[i]['chord']) if rows[i]['chord'] in chords.LABELS[:3] else 3 for i in ids]
    result = {'frames': len(ids), 'pose': pilot.pose_scores(predicted, reference[ids], valid[ids]), 'chords': {},
              'warning': 'Same small scene-grouped test; targets only C1/G2/D2, not sufficient for a per-class deployment claim.'}
    ledger = []
    for name, prediction, auto in [('annotated_points_annotated_references', None, False),
                                    ('predicted_points_annotated_references', predicted, False),
                                    ('predicted_points_predicted_references_with_supplied_order', predicted, True)]:
        x, ok = pilot.feature_table(reference[ids], valid[ids], prediction, auto)
        pred, probability = chords.predict(x, ok, state)
        result['chords'][name] = {**chords.metrics(truth, pred), 'geometry_available': int(ok.sum()), 'frames': len(ok)}
        ledger.extend({'image': rows[i]['image'], 'truth': chords.LABELS[truth[j]], 'condition': name,
                       'prediction': chords.LABELS[pred[j]], 'geometry_available': bool(ok[j]), 'probabilities': probability[j].tolist()}
                      for j, i in enumerate(ids))
    save('test_predictions.json', ledger); save('test_results.json', result)
    pilot.existing(work, ROOT)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'train', 'score'))
    parser.add_argument('--data', default='scratch/finger_fret_20261108/prepared_256')
    parser.add_argument('--base-data', default='scratch/finger_fret_20261108/prepared')
    parser.add_argument('--raw', default='scratch/finger_fret_20261108/albert_data')
    parser.add_argument('--work', default='scratch/finger_fret_20261108')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.base_data, args.raw, args.data)
    elif args.command == 'train':
        train(args.data, args.base_data)
    else:
        score(args.data, args.base_data, args.work)
