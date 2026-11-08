"""Pinned Hugging Face C/G/D image experiment; existing model defaults are untouched."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import time

import cv2
import numpy as np
from core import appearance_features, knn, metrics
from supervised_model import ARCHITECTURE, LABELS, PREPROCESS, load_checkpoint, normalized, prepare_rgb, sha256
from supervised_train import cached_features, cpu_state, evaluate, pretrained, seed_all, train_stage, write_json

HEAD_EPOCHS = (10, 20, 30)
TAIL_EPOCHS = (5, 10, 15)
REVISION = '4781653699f22293e7ee6109871565595737b1a5'


def digest_pixels(array):
    return hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()


def training_group(source):
    capture = re.match(r'frame_(\d{4}-\d{2}-\d{2}) ', source)
    return 'capture_' + capture[1] if capture else source


def prepare(manifest, output, exclude_sources=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Choose a new preparation directory')
    rows = json.loads(Path(manifest).read_text())
    excluded = set(json.loads(Path(exclude_sources).read_text())) if exclude_sources else set()
    candidates, labels = [], {}
    for row in rows:
        if row['split'] not in ('train', 'valid', 'test') or row['chord'] not in LABELS:
            raise ValueError('Unsupported split/class')
        path = Path(row['path'])
        if sha256(path) != row['sha256']:
            raise ValueError('Source image hash mismatch: ' + str(path))
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError('Cannot decode ' + str(path))
        rgb = prepare_rgb(bgr)
        record = {**row, 'source_group': Path(row['remote']).name.split('.rf.')[0],
                  'pixels_sha256': digest_pixels(bgr), 'input_sha256': digest_pixels(rgb),
                  'width': int(bgr.shape[1]), 'height': int(bgr.shape[0])}
        record['training_group'] = training_group(record['source_group'])
        for key in ('source_group', 'pixels_sha256', 'input_sha256'):
            identity = key, record[key]
            if identity in labels and labels[identity] != row['chord']:
                raise ValueError('Conflicting labels for identical source/input')
            labels[identity] = row['chord']
        candidates.append((record, bgr, rgb))
    kept, removed, seen = [], [], set()
    priority = {'test': 0, 'valid': 1, 'train': 2}
    for record, bgr, rgb in sorted(candidates, key=lambda item: (priority[item[0]['split']], item[0]['remote'])):
        if record['source_group'] in excluded:
            removed.append({**record, 'reason': 'Pre-fit visual review: instructional text or chord diagram'})
            continue
        identities = {(key, record[key]) for key in ('source_group', 'pixels_sha256', 'input_sha256')}
        if identities & seen:
            removed.append({**record, 'reason': 'Duplicate named source, decoded pixels or model-visible pixels; test then valid has priority'})
            continue
        seen.update(identities)
        gray, edge, _ = appearance_features(bgr)
        kept.append((record, rgb, np.r_[gray, edge]))
    for split in priority:
        if {r['chord'] for r, _, _ in kept if r['split'] == split} != set(LABELS):
            raise ValueError('Every split must retain all three classes')
    output.mkdir(parents=True)
    write_json(output / 'manifest.json', [r for r, _, _ in kept])
    np.savez_compressed(output / 'inputs.npz', images=np.stack([x for _, x, _ in kept]),
                        appearance=np.stack([x for _, _, x in kept]))
    audit = {'dataset': 'dduka/guitar-chords', 'revision': REVISION,
             'download_manifest_sha256': sha256(manifest), 'manifest_sha256': sha256(output / 'manifest.json'),
             'inputs_sha256': sha256(output / 'inputs.npz'), 'raw_counts': dict(Counter(r['split'] for r in rows)),
             'counts': {s: dict(Counter(r['chord'] for r, _, _ in kept if r['split'] == s)) for s in priority},
             'removed': removed, 'field_of_view': 'Complete supplied image; no bounding boxes or finger/fret annotations provided',
             'excluded_sources': sorted(excluded),
             'training_groups': dict(Counter(r['training_group'] for r, _, _ in kept if r['split'] == 'train')),
             'limits': 'Person/video identities unresolved; named-source and exact-pixel deduplication does not prove independent splits. Supplied test was exposed in earlier project experiments.'}
    write_json(output / 'audit.json', audit)
    print(json.dumps(audit['counts'], indent=2))


def load_data(directory):
    directory = Path(directory)
    rows = json.loads((directory / 'manifest.json').read_text())
    audit = json.loads((directory / 'audit.json').read_text())
    if sha256(directory / 'manifest.json') != audit['manifest_sha256'] or sha256(directory / 'inputs.npz') != audit['inputs_sha256']:
        raise ValueError('Prepared data identity changed')
    with np.load(directory / 'inputs.npz', allow_pickle=False) as a:
        images, appearance = a['images'], a['appearance']
    if images.shape != (len(rows), 224, 224, 3) or images.dtype != np.uint8 or appearance.shape != (len(rows), 512) or not np.isfinite(appearance).all():
        raise ValueError('Invalid prepared arrays')
    return rows, images, appearance, audit


def image_metrics(rows, probabilities):
    p = np.asarray(probabilities)
    if p.shape != (len(rows), 3) or not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError('Invalid probabilities')
    result = metrics([r['chord'] for r in rows], [LABELS[i] for i in p.argmax(1)], labels=LABELS)
    matrix = np.array(result['confusion_matrix'])
    result['recall'] = {c: float(matrix[i, i] / matrix[i].sum()) if matrix[i].sum() else None for i, c in enumerate(LABELS)}
    return result


def records(rows, p, method, **extra):
    return [{**{k: r[k] for k in ('remote', 'path', 'chord', 'split', 'frame_id', 'hold_id', 'instructor_id') if k in r},
             'method': method, **extra, 'prediction': LABELS[int(v.argmax())],
             **{f'p_{c}': float(v[j]) for j, c in enumerate(LABELS)}} for r, v in zip(rows, p)]


def write_predictions(path, rows):
    with Path(path).open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def fit(data, weights, weights_sha256, output, seed=581):
    import torch, torchvision
    output = Path(output)
    if output.exists():
        raise FileExistsError('Choose a new fit directory')
    rows, images, _, audit = load_data(data)
    if sha256(weights) != weights_sha256:
        raise ValueError('Pretrained weights hash mismatch')
    ids = {s: [i for i, r in enumerate(rows) if r['split'] == s] for s in ('train', 'valid')}
    train = [{**rows[i], 'instructor_id': 'unresolved', 'hold_id': rows[i]['training_group']} for i in ids['train']]
    valid = [rows[i] for i in ids['valid']]
    seed_all(seed); model = pretrained(weights); started = time.time()
    # Only train/valid enter forward passes; test and external inputs are scored later.
    print('Caching train/validation features; no test forward passes', flush=True)
    prefix, pooled = cached_features(model, images[ids['train']])
    vp, vf = cached_features(model, images[ids['valid']])
    output.mkdir(parents=True)
    meta = {'architecture': ARCHITECTURE, 'labels': list(LABELS), 'preprocessing': PREPROCESS,
            'input': 'hand', 'dataset': 'dduka/guitar-chords', 'revision': REVISION,
            'training_field_of_view': audit['field_of_view'], 'seed': seed,
            'weights_sha256': weights_sha256, 'manifest_sha256': audit['manifest_sha256'],
            'inputs_sha256': audit['inputs_sha256'], 'train_images': len(train), 'valid_images': len(valid),
            'weighting': 'Equal class then source/capture-group weight; date-named frame sequence shares one group; person identity unresolved',
            'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
            'code_sha256': {f: sha256(Path(__file__).parent / f) for f in ('hf_chords_experiment.py', 'supervised_model.py', 'supervised_train.py', 'core.py')}}
    write_json(output / 'run_metadata.json', meta)
    selection, prediction_rows = {}, []
    for stage, values, validation, grid in [('frozen', pooled, vf, HEAD_EPOCHS), ('finetuned', prefix, vp, TAIL_EPOCHS)]:
        states, predictions, losses = train_stage(model, values, train, grid, stage, seed, validation)
        scores = {epoch: image_metrics(valid, p) for epoch, p in predictions.items()}
        epoch = max(grid, key=lambda e: (scores[e]['macro_f1'], -e))
        selection[stage] = {'epoch': epoch, 'validation': scores}
        model.load_state_dict(states[epoch])
        torch.save({'metadata': {**meta, 'stage': stage, 'selected_epoch': epoch}, 'state_dict': cpu_state(model)}, output / (stage + '.pt'))
        write_json(output / (stage + '_loss.json'), losses)
        for e, p in predictions.items():
            prediction_rows.extend(records(valid, p, stage, epoch=e))
        print(f'{stage}: selected {epoch}, validation macro F1 {scores[epoch]["macro_f1"]:.4f}', flush=True)
    write_json(output / 'selection.json', selection)
    write_predictions(output / 'validation_predictions.csv', prediction_rows)
    write_json(output / 'artifacts.json', {'seconds': time.time() - started,
               'checkpoints': {p.name: sha256(p) for p in output.glob('*.pt')}})


def score(data, fit_directory, output, external=None, split='test'):
    import torch
    output, fit_directory = Path(output), Path(fit_directory)
    if output.exists():
        raise FileExistsError('Choose a new score directory')
    rows, images, appearance, audit = load_data(data)
    train_ids = [i for i, r in enumerate(rows) if r['split'] == 'train']
    if external:
        erows = json.loads((Path(external) / 'manifest.json').read_text())
        ids = [i for i, r in enumerate(erows) if r['split'] == split]
        with np.load(Path(external) / 'inputs.npz', allow_pickle=False) as a:
            selected_images, selected_features = a['hand'][ids], a['appearance_hand'][ids]
        selected = [erows[i] for i in ids]
    else:
        ids = [i for i, r in enumerate(rows) if r['split'] == split]
        selected, selected_images, selected_features = [rows[i] for i in ids], images[ids], appearance[ids]
    if not selected:
        raise ValueError('Empty scoring split')
    meta = json.loads((fit_directory / 'run_metadata.json').read_text())
    if any(meta[k] != audit[k] for k in ('manifest_sha256', 'inputs_sha256')):
        raise ValueError('Scoring training data differs from fit')
    seed_all(meta['seed']); results, predictions = {}, []
    def add(method, p):
        results[method] = {'image': image_metrics(selected, p)}
        if external:
            results[method]['grouped'] = evaluate(selected, p)
        predictions.extend(records(selected, p, method))
    artifacts = json.loads((fit_directory / 'artifacts.json').read_text())
    for stage in ('frozen', 'finetuned'):
        path = fit_directory / (stage + '.pt')
        if sha256(path) != artifacts['checkpoints'][path.name]:
            raise ValueError('Checkpoint changed')
        model, checkpoint = load_checkpoint(path)
        if checkpoint['inputs_sha256'] != meta['inputs_sha256'] or checkpoint['stage'] != stage:
            raise ValueError('Checkpoint identity differs')
        with torch.inference_mode():
            p = np.concatenate([model(torch.from_numpy(normalized(selected_images[s:s+16]))).softmax(1).numpy() for s in range(0, len(selected), 16)])
        add(stage, p)
    y = np.array([rows[i]['chord'] for i in train_ids])
    pred = [knn(appearance[train_ids], y, x, 3)[0] for x in selected_features]
    add('appearance', np.eye(3)[[LABELS.index(c) for c in pred]])
    for i, c in enumerate(LABELS):
        add('constant_' + c, np.tile(np.eye(3)[i], (len(selected), 1)))
    output.mkdir(parents=True); write_json(output / 'metrics.json', results)
    write_predictions(output / 'predictions.csv', predictions)
    write_json(output / 'provenance.json', {'fit': str(fit_directory), 'split': split, 'external': str(external),
               'manifest_sha256': sha256(Path(external or data) / 'manifest.json'),
               'inputs_sha256': sha256(Path(external or data) / 'inputs.npz'),
               'note': 'Exploratory exposed development; person/source independence of Hugging Face collection is unresolved.'})
    print(json.dumps({k: v['image'] for k, v in results.items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare'); p.add_argument('--manifest', required=True); p.add_argument('--output', required=True); p.add_argument('--exclude-sources')
    p = sub.add_parser('fit'); p.add_argument('--data', required=True); p.add_argument('--weights', required=True)
    p.add_argument('--weights-sha256', required=True); p.add_argument('--output', required=True); p.add_argument('--seed', type=int, default=581)
    p = sub.add_parser('score'); p.add_argument('--data', required=True); p.add_argument('--fit', required=True); p.add_argument('--output', required=True)
    p.add_argument('--external'); p.add_argument('--split', default='test')
    a = parser.parse_args()
    if a.command == 'prepare': prepare(a.manifest, a.output, a.exclude_sources)
    elif a.command == 'fit': fit(a.data, a.weights, a.weights_sha256, a.output, a.seed)
    else: score(a.data, a.fit, a.output, a.external, a.split)
