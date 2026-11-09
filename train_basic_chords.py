"""Prepare, fit and evaluate the declared eight-chord expansion without overwriting history."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time
import numpy as np
import basic_chords as model
from supervised_model import sha256

ROOT = Path('results/basic_chords_2026_11_09')
WORK = Path('scratch/basic_chords_20261109')
PARENT = Path('scratch/joint_hybrid_20261109')
PHOTOS = Path('results/finger_fret_full_2026_11_08/manifest.json')


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def names(label):
    return label if label in model.CHORDS else model.UNKNOWN


def prepare():
    if (WORK / 'features.npz').exists():
        raise FileExistsError('Preserve the prepared expansion')
    audit = json.loads(Path('results/joint_hybrid_2026_11_09/data_audit.json').read_text())
    if sha256(PARENT / 'features.npz') != audit['feature_cache_sha256'] or sha256(PARENT / 'rows.json') != audit['private_rows_sha256']:
        raise ValueError('Parent cache changed')
    photos = json.loads(PHOTOS.read_text())
    source = {f'albert:{r.get("raw_pack", "original")}:{r["image"]}': r for r in photos if r['split'] == 'train'}
    rows = json.loads((PARENT / 'rows.json').read_text())['train']
    restored = Counter()
    for row in rows:
        if row['corpus'] == 'albert':
            label = names(source[row['frame_id']]['chord'])
            if label != row['chord']:
                restored[label] += 1
            row['chord'] = label
    with np.load(PARENT / 'features.npz', allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in ('train', 'train_available', 'validation', 'validation_available')}
    valid = [r for r in photos if r['split'] == 'valid']
    arrays['validation_truth'] = np.array([model.LABELS.index(names(r['chord'])) for r in valid])
    groups = {split: {r['scene_group'] for r in photos if r['split'] == split} for split in ('train', 'valid', 'test')}
    assert not (groups['train'] & groups['valid'] or groups['train'] & groups['test'] or groups['valid'] & groups['test'])
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(WORK / 'features.npz', **arrays)
    save(WORK / 'rows.json', {'train': rows, 'validation': valid})
    save(ROOT / 'data_audit.json', {'training_fields': len(rows), 'usable_training_fields': int(arrays['train_available'].sum()),
         'classes': dict(Counter(r['chord'] for r in rows)),
         'usable_classes': dict(Counter(r['chord'] for r, ok in zip(rows, arrays['train_available']) if ok)),
         'restored_explicit_labels': dict(restored), 'validation_fields': len(valid),
         'validation_counts': dict(Counter(names(r['chord']) for r in valid)),
         'photo_scene_groups_disjoint': True, 'photo_manifest_sha256': sha256(PHOTOS),
         'parent_features_sha256': audit['feature_cache_sha256'], 'feature_cache_sha256': sha256(WORK / 'features.npz'),
         'rows_sha256': sha256(WORK / 'rows.json'), 'protocol_sha256': sha256(ROOT / 'PROTOCOL.md'),
         'limits': 'Known source chord labels, predicted joints, unresolved person/near-duplicate identity. Supplemental source dominates new chord training. Not a blind test.'})


def fit():
    if model.MODEL.exists():
        raise FileExistsError('Preserve the first fitted expansion')
    audit = json.loads((ROOT / 'data_audit.json').read_text())
    if sha256(WORK / 'features.npz') != audit['feature_cache_sha256'] or sha256(WORK / 'rows.json') != audit['rows_sha256']:
        raise ValueError('Expansion inputs changed')
    rows = json.loads((WORK / 'rows.json').read_text())['train']
    with np.load(WORK / 'features.npz', allow_pickle=False) as z:
        x, ok = z['train'], z['train_available']
    started = time.perf_counter()
    state = model.fit(x[ok], [r for r, yes in zip(rows, ok) if yes])
    np.savez_compressed(model.MODEL, **state)
    reloaded = model.load_model(model.MODEL)
    for key in state:
        np.testing.assert_array_equal(state[key], reloaded[key])
    save(ROOT / 'model_receipt.json', {'sha256': sha256(model.MODEL), 'labels': model.LABELS,
         'gamma': 1., 'regularization': 1., 'fit_seconds': time.perf_counter() - started,
         'fitted_before_new_evaluation': True, 'model_iteration': 1,
         'protocol_sha256': sha256(ROOT / 'PROTOCOL.md'), 'training_audit_sha256': sha256(ROOT / 'data_audit.json'),
         'model_code_sha256': sha256(model.__file__), 'train_code_sha256': sha256(__file__)})


def metrics(truth, predicted):
    matrix = np.zeros((len(model.LABELS), len(model.LABELS)), int)
    for t, p in zip(truth, predicted):
        matrix[t, p] += 1
    per_class = {}
    for i, label in enumerate(model.LABELS):
        n = int(matrix[i].sum()); tp = int(matrix[i, i]); denominator = int(matrix[i].sum() + matrix[:, i].sum())
        per_class[label] = {'correct': tp, 'total': n, 'recall': tp / n if n else None, 'f1': 2 * tp / denominator if denominator else 0.}
    present = [v['f1'] for c, v in per_class.items() if c != model.UNKNOWN and v['total']]
    total = int(matrix.sum())
    return {'n': total, 'correct': int(matrix.trace()), 'accuracy': float(matrix.trace() / total) if total else None,
            'macro_f1_present_chords': float(np.mean(present)) if present else None,
            'unknown_calls': int(matrix[:, -1].sum()), 'labels': model.LABELS, 'confusion_matrix': matrix.tolist(),
            'per_class': per_class, 'constant_class_accuracy': float(matrix.sum(1).max() / total) if total else None}


def exclusion():
    manifest = json.loads(Path('scratch/ta_feedback_20261108/chord_data/manifest.json').read_text())
    lookup = {r['frame_id']: r for r in manifest if r['split'] == 'external'}
    old = json.loads(Path('results/joint_hybrid_2026_11_09/reused_predictions.json').read_text())['rbf3']
    groups = defaultdict(list)
    for row in old:
        if row['split'] == 'external' and row['truth'] == 0:
            groups[lookup[row['frame_id']]['instructor_id']].append(row['raw'] == 0)
    failed = [source for source, values in groups.items() if not any(values)]
    assert len(failed) == 1 and len(groups[failed[0]]) == 10
    return failed[0]


def score():
    if (ROOT / 'results.json').exists():
        raise FileExistsError('Preserve the first expansion evaluation')
    from joint_graph_experiment import photo, DATA
    from ta_chords_experiment import load_inputs
    from upload_tabs import HybridPredictor
    encoder = HybridPredictor().encoder
    state = model.load_model(model.MODEL)
    photos = json.loads(PHOTOS.read_text())
    with np.load(WORK / 'features.npz', allow_pickle=False) as z:
        validation = model.calls(model.predict(z['validation'], state, z['validation_available']))
        truth = z['validation_truth']
    results = {'photo_validation': metrics(truth, validation)}
    ledger = {'photo_validation': [{'truth': model.LABELS[int(t)], 'prediction': model.LABELS[int(p)]} for t, p in zip(truth, validation)]}
    test = [r for r in photos if r['split'] == 'test']
    features, available = zip(*(encoder.features(photo(r)) for r in test))
    predicted = model.calls(model.predict(np.stack(features), state, np.array(available)))
    truth = [model.LABELS.index(names(r['chord'])) for r in test]
    results['photo_reused_test'] = metrics(truth, predicted)
    ledger['photo_reused_test'] = [{'truth': model.LABELS[int(t)], 'prediction': model.LABELS[int(p)]} for t, p in zip(truth, predicted)]
    rows, images, _ = load_inputs(DATA, 'evaluation')
    x, ok = zip(*(encoder.features(image) for image in images))
    probabilities = model.predict(np.stack(x), state, np.array(ok))
    excluded = exclusion()
    holds = defaultdict(list)
    for i, row in enumerate(rows):
        if row['split'] == 'external':
            holds[row['hold_id']].append(i)
    tutorial = []
    for ids in holds.values():
        row = rows[ids[0]]
        p = int(model.calls(probabilities[ids].mean(0)[None])[0])
        tutorial.append({'truth': row['chord'], 'prediction': model.LABELS[p], 'excluded_source': row['instructor_id'] == excluded})
    for key, values in [('tutorial_original', tutorial), ('tutorial_filtered', [r for r in tutorial if not r['excluded_source']])]:
        ledger[key] = values
        results[key] = metrics([model.LABELS.index(r['truth']) for r in values], [model.LABELS.index(r['prediction']) for r in values])
    for split in ('secondary', 'hf_test'):
        ids = [i for i, r in enumerate(rows) if r['split'] == split]
        labels = model.calls(probabilities[ids])
        truth = [model.LABELS.index(rows[i]['chord']) for i in ids]
        results[split] = metrics(truth, labels)
        ledger[split] = [{'truth': model.LABELS[int(t)], 'prediction': model.LABELS[int(p)]} for t, p in zip(truth, labels)]
    # The unchanged checkpoint is re-counted with the same whole-source exclusion.
    old = json.loads(Path('results/joint_hybrid_2026_11_09/tutorial_hold_predictions.json').read_text())['rbf3']
    old_labels = ('C', 'G', 'D', 'unknown')
    lookup = {r['hold_id']: r['instructor_id'] for r in rows if r['split'] == 'external'}
    old_ledger = [{'truth': old_labels[r['truth']], 'prediction': old_labels[r['raw']], 'excluded_source': lookup[r['hold_id']] == excluded} for r in old]
    exclusion_report = {'reason': 'User-directed source exclusion after inspecting historical errors; not a model improvement',
        'excluded_entire_source': excluded, 'removed_holds': 15, 'original_holds': 30, 'remaining_holds': 15,
        'original_unchanged_model': metrics([model.LABELS.index(r['truth']) for r in old_ledger], [model.LABELS.index(r['prediction']) for r in old_ledger]),
        'filtered_unchanged_model': metrics([model.LABELS.index(r['truth']) for r in old_ledger if not r['excluded_source']], [model.LABELS.index(r['prediction']) for r in old_ledger if not r['excluded_source']]),
        'model_iteration': False, 'historical_scores_preserved': True}
    save(ROOT / 'source_exclusion.json', exclusion_report)
    save(ROOT / 'predictions.json', ledger)
    save(ROOT / 'results.json', {'model_iteration': 1, 'model_sha256': sha256(model.MODEL), 'benchmarks': results,
        'warning': 'Exposed development comparisons; filtered source set was chosen after old scores. No new-player or exact-transcription claim.'})
    np.savez_compressed(WORK / 'comparison_features.npz', x=np.stack(x), available=np.array(ok))
    save(WORK / 'comparison_rows.json', rows)
    print(json.dumps({k: {'correct': v['correct'], 'n': v['n'], 'per_class': {c: f'{d["correct"]}/{d["total"]}' for c, d in v['per_class'].items() if d['total']}} for k, v in results.items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'fit', 'score'))
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    {'prepare': prepare, 'fit': fit, 'score': score}[args.command]()
