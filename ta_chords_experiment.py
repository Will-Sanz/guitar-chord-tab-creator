"""TA-guided augmentation, public-data and finger-relationship comparisons."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
from chord_geometry import affine_view, semantic_features, mediapipe_points, SEMANTIC_SIZE
from core import metrics
from hf_chords_experiment import digest_pixels
from supervised_model import LABELS, normalized, prepare_rgb, sha256
from supervised_train import pretrained, seed_all, write_json

SEED = 581
EPOCHS = (10, 20, 30)
VARIANTS = ('original_rgb', 'pooled_rgb', 'augmented_rgb', 'finger_relationships', 'fingers_lines',
            'unet_relationships', 'unet_lines', 'rgb_unet')


def prepare(work, output):
    work, output = Path(work), Path(output)
    if output.exists():
        raise FileExistsError(output)
    tutorial = json.loads(Path('results/supervised_chords_v1/manifest_crop.json').read_text())
    with np.load('scratch/supervised_data_crop_v1/inputs.npz', allow_pickle=False) as a:
        ti = a['hand']
    hf = json.loads(Path('scratch/hf_chords_20261108/prepared_v2/manifest.json').read_text())
    with np.load('scratch/hf_chords_20261108/prepared_v2/inputs.npz', allow_pickle=False) as a:
        hi = a['images']
    sources = []
    for r, image in zip(tutorial, ti):
        sources.append(({**r, 'corpus': 'tutorial', 'group': r['hold_id']}, image))
    for i, (r, image) in enumerate(zip(hf, hi)):
        if r['split'] == 'valid':
            continue
        sources.append(({**r, 'frame_id': 'hf_' + str(i), 'hold_id': 'hf_' + r['source_group'],
            'source_id': 'huggingface', 'instructor_id': 'hf_unresolved', 'corpus': 'huggingface',
            'group': r['training_group'], 'split': 'train' if r['split'] == 'train' else 'hf_test'}, image))
    keck = json.loads((work / 'keck_manifest.json').read_text())
    for i, r in enumerate(keck):
        if sha256(r['path']) != r['sha256']:
            raise ValueError('Downloaded image identity changed')
        bgr = cv2.imread(r['path'])
        if bgr is None:
            raise ValueError('Undecodable image')
        sources.append(({**r, 'frame_id': 'keck_' + str(i), 'hold_id': 'keck_' + str(i),
            'instructor_id': 'keck_unresolved', 'source_id': 'keck', 'corpus': 'keck',
            'split': 'train', 'group': 'keck_capture_' + r['chord']}, prepare_rgb(bgr)))
    blocked = {digest_pixels(im) for r, im in sources if r['split'] != 'train'}
    seen, kept, removed = {}, [], []
    for row, image in sources:
        digest = digest_pixels(image)
        if row['split'] == 'train' and (digest in blocked or digest in seen):
            if digest in seen and seen[digest] != row['chord']:
                raise ValueError('Conflicting identical image labels')
            removed.append({'frame_id': row['frame_id'], 'reason': 'Identical model pixels; evaluation has priority'})
            continue
        if row['split'] == 'train':
            seen[digest] = row['chord']
        kept.append(({**row, 'input_sha256': digest}, image))
    rows, images = [], []; rng = np.random.default_rng(SEED)
    for row, image in kept:
        for view in range(4 if row['split'] == 'train' else 1):
            angle, shrink, shift = (0., 1., [0., 0.]) if not view else (rng.uniform(-18, 18), rng.uniform(.85, 1.), rng.uniform(-1, 1, 2).tolist())
            result = image if not view else affine_view(image, angle, shrink, shift)[0]
            rows.append({**row, 'original_frame_id': row['frame_id'], 'frame_id': row['frame_id'] + '_v' + str(view),
                'view': view, 'augmentation': {'angle': angle, 'shrink': shrink, 'shift': shift}})
            images.append(result)
    output.mkdir(parents=True)
    np.savez_compressed(output / 'inputs.npz', images=np.stack(images))
    write_json(output / 'manifest.json', rows)
    write_json(output / 'audit.json', {'originals': dict(Counter(r['corpus'] for r, _ in kept if r['split'] == 'train')),
        'training_views': sum(r['split'] == 'train' for r in rows), 'evaluation_counts': dict(Counter(r['split'] for r in rows if r['split'] != 'train')),
        'removed': removed, 'manifest_sha256': sha256(output / 'manifest.json'), 'inputs_sha256': sha256(output / 'inputs.npz'),
        'limits': 'Repeated frames, unresolved public-source person identities, provisional labels; augmented views are not independent data.'})
    print((output / 'audit.json').read_text(), flush=True)


def load_inputs(data, split):
    data = Path(data); audit = json.loads((data / 'audit.json').read_text())
    if sha256(data / 'manifest.json') != audit['manifest_sha256'] or sha256(data / 'inputs.npz') != audit['inputs_sha256']:
        raise ValueError('Prepared data changed')
    all_rows = json.loads((data / 'manifest.json').read_text())
    ids = [i for i, r in enumerate(all_rows) if (r['split'] == 'train') == (split == 'train')]
    with np.load(data / 'inputs.npz', allow_pickle=False) as a:
        images = a['images'][ids]
    return [all_rows[i] for i in ids], images, audit


def encode(data, split, kind, output, weights=None, pose=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    rows, images, audit = load_inputs(data, split)
    started = time.perf_counter(); values = []
    if kind == 'rgb':
        import torch
        seed_all(SEED); model = pretrained(weights)
        with torch.inference_mode():
            for s in range(0, len(images), 16):
                values.extend(model.features(torch.from_numpy(normalized(images[s:s + 16]))).mean((2, 3)).numpy())
    elif kind == 'mp':
        from vision import make_detector
        with make_detector() as detector:
            for i, image in enumerate(images):
                values.append(semantic_features(mediapipe_points(image, detector), image))
                if i % 500 == 0:
                    print(f'MediaPipe {i}/{len(images)}', flush=True)
    else:
        import torch
        from hand_unet import PosePredictor
        torch.set_num_threads(4); model = PosePredictor(pose)
        for image in images:
            values.append(semantic_features(model.predict_rgb(image), image))
    np.savez_compressed(output, features=np.stack(values).astype(np.float32))
    write_json(output.with_suffix('.json'), {'kind': kind, 'split': split, 'rows': len(rows),
        'manifest_sha256': audit['manifest_sha256'], 'features_sha256': sha256(output),
        'weights_sha256': sha256(weights) if weights else None, 'pose_sha256': sha256(pose) if pose else None,
        'detector_sha256': sha256('models/hand_landmarker.task') if kind == 'mp' else None,
        'seconds': time.perf_counter() - started})
    print(f'Encoded {kind} {split}: {len(rows)} in {time.perf_counter()-started:.1f}s', flush=True)


def load_features(data, split):
    data = Path(data); rows, _, audit = load_inputs(data, split); features = {}
    for kind in ('rgb', 'mp', 'unet'):
        path = data / f'{split}_{kind}.npz'; meta = json.loads(path.with_suffix('.json').read_text())
        if meta['manifest_sha256'] != audit['manifest_sha256'] or meta['features_sha256'] != sha256(path) or meta['split'] != split:
            raise ValueError('Feature identity differs')
        with np.load(path, allow_pickle=False) as a:
            features[kind] = a['features']
        expected = 1280 if kind == 'rgb' else 76
        if features[kind].shape != (len(rows), expected) or not np.isfinite(features[kind]).all():
            raise ValueError('Invalid feature matrix')
    return rows, features, audit


def variant_features(features, variant):
    if variant.endswith('rgb'):
        return features['rgb'], np.ones(len(features['rgb']), bool)
    kind = 'unet' if variant.startswith('unet') or variant == 'rgb_unet' else 'mp'
    semantic = features[kind]
    if variant == 'rgb_unet':
        return np.c_[features['rgb'], semantic], np.ones(len(semantic), bool)
    return semantic[:, :SEMANTIC_SIZE] if variant.endswith('relationships') else semantic, semantic[:, -1] > 0


def hierarchical_weights(rows):
    corpora = {r['corpus'] for r in rows}; people, groups, counts = defaultdict(set), defaultdict(set), Counter()
    for r in rows:
        people[r['corpus']].add(r['instructor_id'])
        key = (r['corpus'], r['instructor_id'], r['chord'])
        groups[key].add(r['group']); counts[(*key, r['group'])] += 1
    return np.array([len(rows) / (len(corpora) * len(people[r['corpus']]) * 3 *
        len(groups[r['corpus'], r['instructor_id'], r['chord']]) * counts[r['corpus'], r['instructor_id'], r['chord'], r['group']]) for r in rows], np.float32)


def probabilities(x, state):
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Expected finite feature rows')
    logits = ((x - state['mean']) / state['std']) @ state['weight'].T + state['bias']
    if not np.isfinite(logits).all():
        raise ValueError('Classifier produced nonfinite logits')
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(1, keepdims=True)


def head_fit(x, rows, epochs):
    import torch
    seed_all(SEED); w = hierarchical_weights(rows)
    mean = np.average(x, axis=0, weights=w).astype(np.float32)
    std = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w)).clip(.05).astype(np.float32)
    values = torch.from_numpy(((x - mean) / std).astype(np.float32))
    labels = torch.tensor([LABELS.index(r['chord']) for r in rows]); weights = torch.from_numpy(w)
    head = torch.nn.Linear(x.shape[1], 3)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
    gen = torch.Generator().manual_seed(SEED); states = {}
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[row.get('original_frame_id', row['frame_id'])].append(i)
    originals = list(grouped.values())
    for epoch in range(1, max(epochs) + 1):
        order = torch.randperm(len(originals), generator=gen).tolist()
        for s in range(0, len(originals), 16):
            ids = [i for j in order[s:s + 16] for i in originals[j]]
            optimizer.zero_grad(set_to_none=True)
            loss = (torch.nn.functional.cross_entropy(head(values[ids]), labels[ids], reduction='none') * weights[ids]).mean()
            loss.backward(); optimizer.step()
        if epoch in epochs:
            states[epoch] = {'mean': mean, 'std': std, 'weight': head.weight.detach().numpy().copy(), 'bias': head.bias.detach().numpy().copy()}
    return states


def grouped_metrics(rows, p, available):
    labels = [LABELS[int(v.argmax())] if ok else 'unknown' for v, ok in zip(p, available)]
    frame = metrics([r['chord'] for r in rows], labels, labels=LABELS)
    frame['coverage'] = float(np.mean(available))
    holds = defaultdict(list)
    for i, row in enumerate(rows):
        holds[row['hold_id']].append(i)
    truth, predicted = [], []
    for ids in holds.values():
        truth.append(rows[ids[0]]['chord'])
        good = [i for i in ids if available[i]]
        predicted.append(LABELS[int(p[good].mean(0).argmax())] if good else 'unknown')
    hold = metrics(truth, predicted, labels=LABELS)
    hold['coverage'] = 1 - predicted.count('unknown') / len(predicted)
    matrix = np.array(hold['confusion_matrix'])
    hold['correct_per_class'] = dict(zip(LABELS, matrix.diagonal().tolist()))
    return {'frame': frame, 'hold': hold}


def fit(data, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    rows, features, audit = load_features(data, 'train')
    instructors = sorted({r['instructor_id'] for r in rows if r['corpus'] == 'tutorial'})
    if len(instructors) != 4 or any(r['split'] != 'train' for r in rows):
        raise ValueError('Expected four tutorial instructors, training only')
    output.mkdir(parents=True); summary = {}; started = time.perf_counter(); predictions = []
    for variant in VARIANTS:
        x, available = variant_features(features, variant)
        eligible = np.array([(r['view'] == 0 if variant in ('original_rgb', 'pooled_rgb') else True) and
                             (r['corpus'] != 'keck' if variant == 'original_rgb' else True) for r in rows])
        cv = {e: [] for e in EPOCHS}
        for person in instructors:
            train = np.flatnonzero(eligible & available & np.array([r['instructor_id'] != person for r in rows]))
            valid = np.array([i for i, r in enumerate(rows) if r['instructor_id'] == person and r['view'] == 0])
            states = head_fit(x[train], [rows[i] for i in train], EPOCHS)
            for e, state in states.items():
                p = probabilities(x[valid], state)
                cv[e].extend((int(i), v) for i, v in zip(valid, p))
                predictions.extend({'variant': variant, 'fold': person, 'epoch': e, 'frame_id': rows[i]['frame_id'],
                    'truth': rows[i]['chord'], 'available': bool(available[i]),
                    **{f'p_{c}': float(v[j]) for j, c in enumerate(LABELS)}} for i, v in zip(valid, p))
        scores = {e: grouped_metrics([rows[i] for i, _ in pairs], np.stack([p for _, p in pairs]), np.array([available[i] for i, _ in pairs])) for e, pairs in cv.items()}
        selected = max(EPOCHS, key=lambda e: (scores[e]['hold']['macro_f1'], -e))
        train = np.flatnonzero(eligible & available)
        state = head_fit(x[train], [rows[i] for i in train], (selected,))[selected]
        metadata = {'variant': variant, 'labels': list(LABELS), 'epoch': selected, 'manifest_sha256': audit['manifest_sha256'],
            'input': 'complete fretting-hand RGB crop', 'training_views': len(train), 'seed': SEED,
            'batch': '16 originals, all available views together; original/augmented RGB have equal optimizer steps per epoch',
            'head_learning_rate': .001, 'weight_decay': .01, 'feature_std_floor': .05,
            'selection': 'training-instructor CV only; reused evaluation labels excluded',
            'feature_dependencies': {k: json.loads((Path(data) / f'train_{k}.json').read_text()) for k in ('rgb', 'mp', 'unet')}}
        np.savez_compressed(output / (variant + '.npz'), **state, metadata=np.array(json.dumps(metadata)))
        summary[variant] = {'epoch': selected, 'cv': scores, 'training_views': len(train), 'checkpoint_sha256': sha256(output / (variant + '.npz'))}
        print(variant, selected, scores[selected]['hold']['macro_f1'], flush=True)
        write_json(output / 'selection.json', summary)
    selected = max(VARIANTS, key=lambda v: (summary[v]['cv'][summary[v]['epoch']]['hold']['macro_f1'], -VARIANTS.index(v)))
    write_json(output / 'selected.json', {'variant': selected, 'seconds': time.perf_counter() - started,
        'plan_sha256': sha256('results/ta_feedback_2026_11_08/PLAN.md'),
        'code_sha256': {name: sha256(name) for name in ('ta_chords_experiment.py', 'chord_geometry.py', 'hand_unet.py')}})
    with (output / 'cv_predictions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0])); writer.writeheader(); writer.writerows(predictions)
    print('Selected:', selected, flush=True)


def score(data, fitted, output):
    output, fitted = Path(output), Path(fitted)
    if output.exists():
        raise FileExistsError(output)
    rows, features, audit = load_features(data, 'evaluation'); results = {}; predictions = []
    for variant in VARIANTS + tuple('constant_' + c for c in LABELS):
        if variant.startswith('constant_'):
            p = np.tile(np.eye(3)[LABELS.index(variant[-1])], (len(rows), 1)); available = np.ones(len(rows), bool)
        else:
            x, available = variant_features(features, variant)
            with np.load(fitted / (variant + '.npz'), allow_pickle=False) as a:
                state = {k: a[k] for k in ('mean', 'std', 'weight', 'bias')}; meta = json.loads(str(a['metadata']))
            if meta['manifest_sha256'] != audit['manifest_sha256']:
                raise ValueError('Checkpoint data identity differs')
            p = probabilities(x, state)
        results[variant] = {}
        for split in sorted({r['split'] for r in rows}):
            ids = [i for i, r in enumerate(rows) if r['split'] == split]
            results[variant][split] = grouped_metrics([rows[i] for i in ids], p[ids], available[ids])
        for i, row in enumerate(rows):
            predictions.append({**{k: row[k] for k in ('frame_id', 'hold_id', 'instructor_id', 'chord', 'split')},
                'variant': variant, 'available': bool(available[i]), 'prediction': LABELS[int(p[i].argmax())] if available[i] else 'unknown',
                **{f'p_{c}': float(p[i, j]) for j, c in enumerate(LABELS)}})
    output.mkdir(parents=True); write_json(output / 'metrics.json', results)
    with (output / 'predictions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0])); writer.writeheader(); writer.writerows(predictions)
    print(json.dumps({v: {s: r['hold'] for s, r in m.items()} for v, m in results.items()}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('prepare'); q.add_argument('--work', required=True); q.add_argument('--output', required=True)
    q = sub.add_parser('encode'); q.add_argument('--data', required=True); q.add_argument('--split', choices=('train', 'evaluation'), required=True)
    q.add_argument('--kind', choices=('rgb', 'mp', 'unet'), required=True); q.add_argument('--output', required=True); q.add_argument('--weights'); q.add_argument('--pose')
    q = sub.add_parser('fit'); q.add_argument('--data', required=True); q.add_argument('--output', required=True)
    q = sub.add_parser('score'); q.add_argument('--data', required=True); q.add_argument('--fit', required=True); q.add_argument('--output', required=True)
    a = p.parse_args()
    if a.command == 'prepare': prepare(a.work, a.output)
    elif a.command == 'encode': encode(a.data, a.split, a.kind, a.output, a.weights, a.pose)
    elif a.command == 'fit': fit(a.data, a.output)
    else: score(a.data, a.fit, a.output)
