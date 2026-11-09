"""One declared corrective fit with image context and more eight-chord training data."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
import basic_chords_rgb as model
from basic_chords import LABELS, calls
from joint_graph_experiment import photo, DATA
from supervised_model import prepare_rgb, sha256
from train_basic_chords import save, metrics, names, PHOTOS, exclusion

ROOT = model.ROOT
WORK = Path('scratch/basic_chords_rgb_20261109')


def pixel_digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def prepare():
    if (WORK / 'features.npz').exists():
        raise FileExistsError('Preserve the prepared second expansion')
    rows = json.loads(Path('scratch/basic_chords_20261109/rows.json').read_text())['train']
    manifest = json.loads((DATA / 'manifest.json').read_text())
    lookup = {r['frame_id']: i for i, r in enumerate(manifest)}
    ids = [lookup[r['frame_id']] for r in rows if r['corpus'] != 'albert']
    audit = json.loads((DATA / 'audit.json').read_text())
    if sha256(DATA / 'manifest.json') != audit['manifest_sha256'] or sha256(DATA / 'inputs.npz') != audit['inputs_sha256']:
        raise ValueError('Original image cache changed')
    with np.load(DATA / 'inputs.npz', allow_pickle=False) as z:
        original_images = iter(z['images'][ids])
    photos = json.loads(PHOTOS.read_text())
    photo_lookup = {f'albert:{r.get("raw_pack", "original")}:{r["image"]}': r for r in photos}
    with np.load('scratch/joint_hybrid_20261109/features.npz', allow_pickle=False) as z:
        original_joints = z['train']
    blocked = {pixel_digest(photo(r)) for r in photos if r['split'] in ('valid', 'test')}
    encoder = model.Encoder()
    features, kept, seen, removed = [], [], {}, Counter()
    def add(row, image, joints=None):
        digest = pixel_digest(image)
        if digest in blocked:
            removed['evaluation_pixel_overlap'] += 1
            return
        if digest in seen:
            if seen[digest] != row['chord']:
                raise ValueError('Conflicting labels on identical model input')
            removed['same_label_duplicate'] += 1
            return
        seen[digest] = row['chord']
        features.append(encoder.features(image, joints)); kept.append(row)
    for i, row in enumerate(rows):
        image = photo(photo_lookup[row['frame_id']]) if row['corpus'] == 'albert' else next(original_images)
        add(row, image, original_joints[i])
        if i % 200 == 0:
            print('encoded original', i, 'of', len(rows), flush=True)
    downloads = json.loads((WORK / 'download_manifest.json').read_text())
    for i, row in enumerate(downloads):
        if sha256(row['path']) != row['sha256']:
            raise ValueError('Added training source changed')
        bgr = cv2.imread(row['path'])
        if bgr is None:
            raise ValueError('Added training image could not be decoded')
        record = {**row, 'corpus': 'keck', 'instructor_id': 'keck_unresolved',
                  'group': 'keck_capture_' + row['chord'], 'frame_id': 'keck_add_' + str(i)}
        add(record, prepare_rgb(bgr))
        if i % 100 == 0:
            print('encoded added', i, 'of', len(downloads), flush=True)
    np.savez_compressed(WORK / 'features.npz', train=np.stack(features))
    save(WORK / 'rows.json', kept)
    save(ROOT / 'data_audit.json', {'training_fields': len(kept), 'classes': dict(Counter(r['chord'] for r in kept)),
         'added_source_candidates': len(downloads), 'removed': dict(removed),
         'feature_cache_sha256': sha256(WORK / 'features.npz'), 'rows_sha256': sha256(WORK / 'rows.json'),
         'download_manifest_sha256': sha256(WORK / 'download_manifest.json'), 'feature_size': model.SIZE,
         'backbone_sha256': model.BACKBONE_SHA, 'photo_manifest_sha256': sha256(PHOTOS),
         'protocol_sha256': sha256(Path('results/basic_chords_2026_11_09/PROTOCOL_RGB.md')),
         'limits': 'Representation and training data change together. Keck capture labels provisional; person independence and near-duplicates unresolved; no human contact/voicing verification.'})


def fit():
    if (ROOT / 'model.npz').exists():
        raise FileExistsError('Preserve the second fitted model')
    audit = json.loads((ROOT / 'data_audit.json').read_text())
    if sha256(WORK / 'features.npz') != audit['feature_cache_sha256'] or sha256(WORK / 'rows.json') != audit['rows_sha256']:
        raise ValueError('Second-model inputs changed')
    rows = json.loads((WORK / 'rows.json').read_text())
    with np.load(WORK / 'features.npz', allow_pickle=False) as z:
        x = z['train']
    started = time.perf_counter()
    state = model.fit(x, rows)
    np.savez_compressed(ROOT / 'model.npz', **state)
    loaded = model.load_model(ROOT / 'model.npz')
    for key in state:
        np.testing.assert_array_equal(state[key], loaded[key])
    save(ROOT / 'model_receipt.json', {'sha256': sha256(ROOT / 'model.npz'), 'labels': LABELS,
         'model_iteration': 2, 'gamma': 1., 'regularization': 1., 'fit_seconds': time.perf_counter() - started,
         'model_code_sha256': sha256(model.__file__), 'train_code_sha256': sha256(__file__),
         'frozen_before_evaluation': True, 'audit_sha256': sha256(ROOT / 'data_audit.json')})


def score():
    if (ROOT / 'results.json').exists():
        raise FileExistsError('Preserve the second-model evaluation')
    from ta_chords_experiment import load_inputs
    encoder = model.Encoder()
    state = model.load_model(ROOT / 'model.npz')
    photos = json.loads(PHOTOS.read_text())
    results, ledger = {}, {}
    for split, key in [('valid', 'photo_validation'), ('test', 'photo_reused_test')]:
        rows = [r for r in photos if r['split'] == split]
        p = model.predict(np.stack([encoder.features(photo(r)) for r in rows]), state)
        truth = [LABELS.index(names(r['chord'])) for r in rows]
        labels = calls(p)
        results[key] = metrics(truth, labels)
        ledger[key] = [{'truth': LABELS[int(t)], 'prediction': LABELS[int(v)]} for t, v in zip(truth, labels)]
    rows, images, _ = load_inputs(DATA, 'evaluation')
    with np.load('scratch/basic_chords_20261109/comparison_features.npz', allow_pickle=False) as z:
        joints = z['x']
    x = np.stack([encoder.features(image, joint) for image, joint in zip(images, joints)])
    p = model.predict(x, state)
    excluded = exclusion()
    holds = defaultdict(list)
    for i, row in enumerate(rows):
        if row['split'] == 'external':
            holds[row['hold_id']].append(i)
    tutorial = [{'truth': rows[ids[0]]['chord'], 'prediction': LABELS[int(calls(p[ids].mean(0)[None])[0])],
                 'excluded_source': rows[ids[0]]['instructor_id'] == excluded} for ids in holds.values()]
    for key, values in [('tutorial_original', tutorial), ('tutorial_filtered', [r for r in tutorial if not r['excluded_source']])]:
        results[key] = metrics([LABELS.index(r['truth']) for r in values], [LABELS.index(r['prediction']) for r in values])
        ledger[key] = values
    for split in ('secondary', 'hf_test'):
        ids = [i for i, r in enumerate(rows) if r['split'] == split]
        labels = calls(p[ids]); truth = [LABELS.index(rows[i]['chord']) for i in ids]
        results[split] = metrics(truth, labels)
        ledger[split] = [{'truth': LABELS[int(t)], 'prediction': LABELS[int(v)]} for t, v in zip(truth, labels)]
    save(ROOT / 'predictions.json', ledger)
    save(ROOT / 'results.json', {'model_iteration': 2, 'model_sha256': sha256(ROOT / 'model.npz'), 'benchmarks': results,
                               'warning': 'Reused, exposed development comparisons. Filter chosen after historical errors. Not an independent new-player test.'})
    print(json.dumps({k: {c: f'{v["correct"]}/{v["total"]}' for c, v in r['per_class'].items() if v['total']} for k, r in results.items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'fit', 'score'))
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    {'prepare': prepare, 'fit': fit, 'score': score}[args.command]()
