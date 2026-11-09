"""Independent standard-library recount of frozen geometry prediction ledgers."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
LABELS = ['C', 'G', 'D', 'unknown']


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(rows, saved, key='prediction'):
    matrix = [[0] * 4 for _ in LABELS]
    for row in rows:
        matrix[LABELS.index(row['truth'])][LABELS.index(row[key])] += 1
    assert matrix == saved['confusion_matrix']
    assert sum(map(sum, matrix)) == len(rows)
    for i, label in enumerate(LABELS):
        correct, total, called = matrix[i][i], sum(matrix[i]), sum(r[i] for r in matrix)
        actual = saved['per_class'][label]
        assert (correct, total) == (actual['correct'], actual['total'])
        assert math.isclose(actual['recall'], correct / max(total, 1), abs_tol=1e-12)
        assert math.isclose(actual['f1'], 2 * correct / max(total + called, 1), abs_tol=1e-12)
    assert saved['target_correct'] == sum(matrix[i][i] for i in range(3))
    assert saved['target_total'] == sum(sum(r) for r in matrix[:3])
    assert math.isclose(saved['target_coverage'], sum(sum(r[:3]) for r in matrix[:3]) / max(saved['target_total'], 1), abs_tol=1e-12)
    assert math.isclose(saved['target_macro_f1'], sum(saved['per_class'][s]['f1'] for s in LABELS[:3]) / 3, abs_tol=1e-12)


def main():
    freeze = read(HERE / 'final_selection.json')
    verified = []
    for name in freeze['variants']:
        root = RESULTS / name
        selection, result = read(root / 'selection.json'), read(root / 'test_results.json')
        ledger = read(root / 'test_predictions.json')
        head_root = RESULTS / 'finger_fret_2026_11_08' if name == 'finger_fret_refine_2026_11_08' else root
        threshold = read(head_root / 'head_selection.json')['selected']['threshold']
        for row in ledger:
            prob = row['probabilities']
            assert len(prob) == 4 and all(math.isfinite(p) and 0 <= p <= 1 for p in prob)
            assert math.isclose(sum(prob), 1, abs_tol=1e-6)
            best = max(range(4), key=lambda i: prob[i])
            expected = LABELS[best] if row['geometry_available'] and prob[best] >= threshold else 'unknown'
            assert row['prediction'] == expected

        for condition, metric in result['chords'].items():
            subset = [row for row in ledger if row['condition'] == condition]
            assert len(subset) == 25 and len({r['image'] for r in subset}) == 25
            assert {s: sum(r['truth'] == s for r in subset) for s in LABELS} == dict(zip(LABELS, [1, 2, 2, 20]))
            check(subset, metric)
            assert metric['geometry_available'] == sum(r['geometry_available'] for r in subset)
        existing, metrics = read(root / 'existing_predictions.json'), read(root / 'existing_results.json')
        assert len(existing) == 30 and len({r['hold_id'] for r in existing}) == 30
        assert all(sum(r['truth'] == s for r in existing) == 10 for s in LABELS[:3])
        if name in ('finger_fret_2026_11_08', 'finger_fret_refine_2026_11_08'):
            check(existing, metrics['semantic'], 'semantic_prediction')
            check(existing, metrics['rgb'], 'rgb_prediction')
            assisted = [{**r, 'prediction': r.get('manual_board_assisted_prediction', 'unknown')} for r in existing]
            check(assisted, metrics['calibrated_board_all_frames'])
            check(assisted[12:21], metrics['calibrated_board_subset'])
        else:
            check(existing, metrics['predicted_references'])
            assisted = [{**r, 'prediction': r.get('calibrated_prediction', 'unknown')} for r in existing]
            check(assisted, metrics['calibrated_all_frames'])
            check(assisted[12:21], metrics['calibrated_closeup_subset'])
        for row in existing:
            contacts = row.get('physical_candidates', [])
            for candidate in contacts.values() if isinstance(contacts, dict) else contacts:
                assert candidate['contact_verified'] is False
        artifacts = read(root / 'artifacts.json')
        pose = root / ('selected_pose.pt' if name in ('finger_fret_2026_11_08', 'finger_fret_refine_2026_11_08') else 'pose.pt')
        assert digest(pose) == artifacts['pose_sha256']
        assert digest(root / 'geometry_chords.npz') == artifacts.get('head_sha256', artifacts.get('semantic_head_sha256'))
        if 'pose_sha256' in selection: assert digest(pose) == selection['pose_sha256']
        assert read(root / 'latency.json')['iterations'] == 100
        verified.append(name)
    selected = read(RESULTS / freeze['selected'] / 'selection.json')
    frozen_candidate = next(r for r in freeze['named_candidates'] if r['name'] == freeze['selected'])
    assert selected['pose_sha256'] == frozen_candidate['pose_sha256']
    assert selected['head_sha256'] == frozen_candidate['head_sha256']
    assert freeze['test_scores_inspected_during_selection'] is False and freeze['deployment_approved'] is False
    root = RESULTS / freeze['selected']
    rows = read(root / 'reused_predictions.json'); result = read(root / 'reused_results.json')
    assert len(rows) == 143 and len({r['frame_id'] for r in rows}) == 143
    for split, metric in result['partitions'].items():
        subset = [{**r, 'truth': r['chord']} for r in rows if r['split'] == split]
        check(subset, metric['geometry_frame']); check(subset, metric['rgb_frame'], 'rgb_prediction')
        if split == 'external':
            grouped = defaultdict(list)
            for row in subset: grouped[row['hold_id']].append(row)
            holds = []
            for values in grouped.values():
                assert len(values) == 2 and len({r['truth'] for r in values}) == 1
                prob = [sum(r['probabilities'][i] for r in values) / 2 for i in range(4)]
                best = max(range(4), key=lambda i: prob[i])
                prediction = LABELS[best] if prob[best] >= freeze['head_threshold'] else 'unknown'
                rgb = [sum(r['rgb_probabilities'][i] for r in values) / 2 for i in range(3)]
                holds.append({'truth': values[0]['truth'], 'prediction': prediction, 'rgb_prediction': LABELS[max(range(3), key=lambda i: rgb[i])]})
            check(holds, metric['geometry_hold']); check(holds, metric['rgb_hold'], 'rgb_prediction')
    for split, key, expected in [('external', 'rgb_hold', [1, 9, 10]), ('secondary', 'rgb_frame', [0, 11, 14]), ('hf_test', 'rgb_frame', [12, 7, 11])]:
        assert [result['partitions'][split][key]['per_class'][s]['correct'] for s in LABELS[:3]] == expected
    assert read(RESULTS / 'finger_fret_full_2026_11_08/assignment_preservation.json')['unchanged']
    print(json.dumps({'ok': True, 'variants': verified, 'public_photos_per_variant': 25, 'design_holds_per_variant': 30, 'reused_development_frames': 143, 'unknowns_retained': True}))


if __name__ == '__main__': main()
