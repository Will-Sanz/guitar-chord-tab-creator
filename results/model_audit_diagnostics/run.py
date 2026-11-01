"""Three predeclared causal diagnostic families; no parameter/model selection."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from core import appearance_features, knn, metrics
from online_experiment import extract, evaluate, check_source, validate_protocol, LABELS
from predict import crop_roi


def stats(samples, indices, predicted):
    assert len(indices) == len(predicted) and len(indices) == len(set(indices))
    truth = [samples[i]['chord'] for i in indices]
    result = metrics(truth, predicted, labels=LABELS)
    matrix = result['confusion_matrix']
    result['class_denominators'] = dict(Counter(truth))
    result['per_class_recall'] = {label: matrix[j][j] / sum(matrix[j]) if sum(matrix[j]) else None
                                  for j, label in enumerate(LABELS)}
    groups = {}
    for i, pred in zip(indices, predicted):
        row = samples[i]
        group = groups.setdefault((row['source_group'], row['chord']), {'truth': row['chord'], 'predictions': []})
        group['predictions'].append(pred)
    result['source_class_majorities'] = [
        {'source_group': key[0], 'truth': group['truth'],
         'majority_prediction': Counter(group['predictions']).most_common(1)[0][0]}
        for key, group in groups.items()]
    result['source_class_majority_accuracy'] = sum(r['truth'] == r['majority_prediction']
                                                   for r in result['source_class_majorities']) / len(groups)
    return result


def predict(x, samples, train, queries):
    assert len(train) >= 3 and {samples[i]['chord'] for i in train} == set(LABELS)
    labels = np.array([samples[i]['chord'] for i in train])
    return [knn(x[train], labels, x[i], 3)[0] for i in queries]


def training_checks(samples, x):
    train = [i for i, r in enumerate(samples) if r['split'] == 'train']
    results = {}
    resub = predict(x, samples, train, train)
    results['self_included_plumbing_only'] = stats(samples, train, resub)
    loo, near = [], []
    for i in train:
        other = [j for j in train if j != i]
        loo += predict(x, samples, other, [i])
        distances = np.linalg.norm(x[other] - x[i], axis=1)
        ids = np.argsort(distances, kind='stable')[:3]
        def hold(row):
            return row['video'], row['chord'], row['start'], row['end']
        same_class_other_creator = [j for j in other if samples[j]['chord'] == samples[i]['chord']
                                    and samples[j]['creator_group'] != samples[i]['creator_group']]
        wrong_class_same_creator = [j for j in other if samples[j]['chord'] != samples[i]['chord']
                                    and samples[j]['creator_group'] == samples[i]['creator_group']]
        correct_distance = float(np.linalg.norm(x[same_class_other_creator] - x[i], axis=1).min())
        wrong_distance = float(np.linalg.norm(x[wrong_class_same_creator] - x[i], axis=1).min())
        near.append({'sample_index': i, 'creator': samples[i]['creator_group'], 'chord': samples[i]['chord'],
                     'same_hold_neighbor_count': sum(hold(samples[other[j]]) == hold(samples[i]) for j in ids),
                     'same_source_neighbor_count': sum(samples[other[j]]['source_group'] == samples[i]['source_group'] for j in ids),
                     'same_instructor_neighbor_count': sum(samples[other[j]]['creator_group'] == samples[i]['creator_group'] for j in ids),
                     'nearest_other_frame_distance': float(distances[ids[0]]),
                     'exact_feature_ties_excluding_self': int((distances <= 1e-6).sum()),
                     'nearest_wrong_chord_same_instructor_distance': wrong_distance,
                     'nearest_correct_chord_other_instructor_distance': correct_distance})
    results['leave_one_frame_out_same_hold_leakage_expected'] = stats(samples, train, loo)
    results['neighborhood_summary'] = {
        'queries': len(near), 'neighbor_slots': 3 * len(near),
        **{name + '_fraction': sum(r[name + '_count'] for r in near) / (3 * len(near))
           for name in ('same_hold_neighbor', 'same_source_neighbor', 'same_instructor_neighbor')},
        'queries_with_exact_feature_duplicate': sum(r['exact_feature_ties_excluding_self'] > 0 for r in near),
        'median_nearest_other_frame_distance': float(np.median([r['nearest_other_frame_distance'] for r in near])),
        'wrong_chord_same_instructor_closer_than_correct_other_instructor': sum(
            r['nearest_wrong_chord_same_instructor_distance'] < r['nearest_correct_chord_other_instructor_distance'] for r in near),
        'per_creator': {creator: {
            'n': sum(r['creator'] == creator for r in near),
            'wrong_same_instructor_closer': sum(r['creator'] == creator and r['nearest_wrong_chord_same_instructor_distance']
                                               < r['nearest_correct_chord_other_instructor_distance'] for r in near)}
            for creator in sorted({r['creator'] for r in near})}}
    for name, field in [('leave_original_source_out', 'source_group'), ('leave_instructor_out', 'creator_group')]:
        by_index, folds = {}, []
        for group in sorted({samples[i][field] for i in train}):
            fit = [i for i in train if samples[i][field] != group]
            test = [i for i in train if samples[i][field] == group]
            assert not {samples[i][field] for i in fit} & {samples[i][field] for i in test}
            pred = predict(x, samples, fit, test)
            for i, label in zip(test, pred):
                assert i not in by_index
                by_index[i] = label
            folds.append({'held_group': group, 'training_rows': len(fit), 'held_rows': len(test),
                          'truth_counts': dict(Counter(samples[i]['chord'] for i in test)),
                          'correct': sum(p == samples[i]['chord'] for p, i in zip(pred, test)),
                          'predicted_counts': dict(Counter(pred))})
        assert set(by_index) == set(train)
        results[name] = {'pooled_out_of_fold': stats(samples, train, [by_index[i] for i in train]),
                         'folds': folds, 'predictions_by_sample': by_index}
    return results, near


def block_checks(samples, x):
    train = [i for i, r in enumerate(samples) if r['split'] == 'train']
    valid = [i for i, r in enumerate(samples) if r['split'] == 'valid']
    variants = {'full': x, 'intensity_only': np.c_[x[:, :256], np.zeros_like(x[:, 256:])],
                'edge_only': np.c_[np.zeros_like(x[:, :256]), x[:, 256:]]}
    result, predictions = {}, {}
    for name, values in variants.items():
        pred = predict(values, samples, train, valid)
        predictions[name] = pred
        result[name] = stats(samples, valid, pred)
    margins = []
    for rownum, i in enumerate(valid):
        label = predictions['full'][rownum]
        if label == samples[i]['chord']:
            continue
        right = [j for j in train if samples[j]['chord'] == samples[i]['chord']]
        wrong = [j for j in train if samples[j]['chord'] == label]
        good = min(right, key=lambda j: float(np.linalg.norm(x[j] - x[i])))
        bad = min(wrong, key=lambda j: float(np.linalg.norm(x[j] - x[i])))
        parts = {}
        for name, sl in [('intensity', slice(0, 256)), ('edge_density', slice(256, 512))]:
            parts[name] = {'nearest_winning_wrong_class_squared_distance': float(((x[bad, sl] - x[i, sl]) ** 2).sum()),
                           'nearest_correct_class_squared_distance': float(((x[good, sl] - x[i, sl]) ** 2).sum())}
            parts[name]['wrong_minus_correct_margin'] = parts[name]['nearest_winning_wrong_class_squared_distance'] - parts[name]['nearest_correct_class_squared_distance']
        total = sum(v['wrong_minus_correct_margin'] for v in parts.values())
        direct = float(((x[bad] - x[i]) ** 2).sum() - ((x[good] - x[i]) ** 2).sum())
        assert abs(total - direct) < 1e-5
        a, b = parts['intensity']['wrong_minus_correct_margin'], parts['edge_density']['wrong_minus_correct_margin']
        pattern = ('both_favor_wrong' if a < 0 and b < 0 else 'intensity_favors_wrong_edge_favors_correct' if a < 0
                   else 'edge_favors_wrong_intensity_favors_correct' if b < 0 else 'nearest_correct_closer_but_majority_wrong')
        margins.append({'sample_index': i, 'truth': samples[i]['chord'], 'prediction': label,
                        'nearest_correct_sample_index': good, 'nearest_winning_wrong_sample_index': bad,
                        'components': parts, 'total_margin': total, 'pattern': pattern})
    result['wrong_vote_margin_patterns'] = dict(Counter(r['pattern'] for r in margins))
    result['mask_block_interventions'] = {name: {
        'prediction_changes': sum(a != b for a, b in zip(predictions['full'], pred)),
        'corrected_errors': sum(a != samples[i]['chord'] and b == samples[i]['chord'] for i, a, b in zip(valid, predictions['full'], pred)),
        'new_errors': sum(a == samples[i]['chord'] and b != samples[i]['chord'] for i, a, b in zip(valid, predictions['full'], pred))}
        for name, pred in predictions.items() if name != 'full'}
    result['predictions'] = predictions
    return result, margins


def masked_checks(samples, x, bands):
    variants = {'retained_band': [], 'retained_periphery': []}
    for i, row in enumerate(samples):
        cap = cv2.VideoCapture(str(ROOT / row['video']))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, row['seconds'] * 1000)
            ok, frame = cap.read()
            if not ok: raise ValueError('Cannot decode frozen sample')
        finally:
            cap.release()
        im = cv2.resize(crop_roi(frame, row['tight_roi'])[0], (128, 128))
        a, b, c, d = [int(v * 128) for v in bands[row['creator_group']]]
        retained = np.full_like(im, 128)
        retained[b:d, a:c] = im[b:d, a:c]
        outside = im.copy()
        outside[b:d, a:c] = 128
        for name, image in [('retained_band', retained), ('retained_periphery', outside)]:
            gray, edge, _ = appearance_features(image)
            variants[name].append(np.r_[gray, edge])
        if row['creator_group'] == 'tony_valley':
            np.testing.assert_array_equal(variants['retained_band'][-1], x[i])
            assert not np.any(variants['retained_periphery'][-1])
    train = [i for i, r in enumerate(samples) if r['split'] == 'train']
    valid = [i for i, r in enumerate(samples) if r['split'] == 'valid']
    original = predict(x, samples, train, valid)
    results = {}
    for name, values in variants.items():
        values = np.asarray(values)
        assert values.shape == (148, 512) and np.isfinite(values).all()
        pred = predict(values, samples, train, valid)
        results[name] = stats(samples, valid, pred)
        results[name]['predictions'] = pred
        results[name]['changed_from_original'] = sum(a != b for a, b in zip(original, pred))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError('Choose a new output directory')
    procedure_path = Path(__file__).with_name('procedure.json')
    procedure = json.loads(procedure_path.read_text())
    protocols, features, samples = {}, {}, {}
    for version, info in procedure['protocols'].items():
        path = ROOT / info['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info['sha256']
        p = json.loads(path.read_text())
        validate_protocol(p['intervals'])
        used = {r['video'] for r in p['intervals']}
        hashes = {s['video']: check_source(ROOT / s['video'], s)
                  for s in p['online_sources'] + p['local_sources'] if s['video'] in used}
        reference = json.loads((ROOT / f'results/online_pilot_{version}/metrics.json').read_text())
        assert set(hashes) == used and hashes == reference['source_sha256']
        rows, values, _ = extract(p['intervals'])
        assert rows == json.loads((ROOT / f'results/online_pilot_{version}/sample_manifest.json').read_text())
        for name, value in values.items(): assert evaluate(rows, value)[0] == reference['results'][name]
        protocols[version], samples[version], features[version] = p, rows, values
    assert samples['v7'][:112] == samples['v5']
    assert all(np.array_equal(features['v7'][k][:112], v) for k, v in features['v5'].items())
    training, neighborhood = training_checks(samples['v7'], features['v7']['tight_edges'])
    blocks, margins = {}, {}
    for version in ('v5', 'v7'):
        blocks[version], margins[version] = block_checks(samples[version], features[version]['tight_edges'])
        assert blocks[version]['intensity_only']['accuracy'] == evaluate(samples[version], features[version]['tight_gray'])[0]['accuracy']
    masks = masked_checks(samples['v7'], features['v7']['tight_edges'], procedure['diagnostic_3']['bands_by_creator'])
    result = {'procedure_sha256': hashlib.sha256(procedure_path.read_bytes()).hexdigest(),
              'baseline_checks_passed': True, 'training_only': training, 'descriptor_block_interventions': blocks,
              'spatial_band_interventions': masks, 'reserved_test_accessed': False,
              'model_or_parameter_selection': False, 'opencv': cv2.__version__, 'numpy': np.__version__}
    args.output.mkdir(parents=True)
    for name, value in [('metrics.json', result), ('training_neighborhoods.json', neighborhood), ('distance_block_margins.json', margins)]:
        (args.output / name).write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps({
        'training_accuracies': {k: v['accuracy'] for k, v in training.items() if 'accuracy' in v},
        'leave_source_accuracy': training['leave_original_source_out']['pooled_out_of_fold']['accuracy'],
        'leave_instructor_accuracy': training['leave_instructor_out']['pooled_out_of_fold']['accuracy'],
        'neighborhood': training['neighborhood_summary'],
        'block_accuracies': {v: {k: z['accuracy'] for k, z in r.items() if isinstance(z, dict) and 'accuracy' in z} for v, r in blocks.items()},
        'spatial_accuracies': {k: v['accuracy'] for k, v in masks.items()}}, indent=2))


if __name__ == '__main__':
    main()
