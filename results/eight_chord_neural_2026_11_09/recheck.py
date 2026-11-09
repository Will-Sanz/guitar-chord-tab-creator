"""Independent standard-library prediction/count/confusion and checkpoint audit."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

LABELS = ('G', 'C', 'D', 'A', 'E', 'Em', 'Am', 'Dm', 'unknown')


def recount(rows, metrics):
    matrix = [[0] * 9 for _ in LABELS]
    for row in rows:
        matrix[LABELS.index(row['truth'])][LABELS.index(row['prediction'])] += 1
        if 'probabilities' in row:
            p = row['probabilities']; assert len(p) == 9 and abs(sum(p) - 1) < 1e-5 and min(p) >= 0
            label = LABELS[max(range(9), key=lambda i: p[i])] if max(p) >= .4 else 'unknown'
            assert label == row['prediction']
    assert matrix == metrics['confusion_matrix']
    assert sum(map(sum, matrix)) == metrics['n'] == len(rows)
    assert sum(matrix[i][i] for i in range(9)) == metrics['correct']
    assert sum(row[-1] for row in matrix) == metrics['unknown_calls']
    f1 = []
    for i, chord in enumerate(LABELS):
        correct, n = matrix[i][i], sum(matrix[i]); denominator = n + sum(row[i] for row in matrix)
        value = 2 * correct / denominator if denominator else 0
        assert metrics['per_class'][chord]['correct'] == correct and metrics['per_class'][chord]['total'] == n
        assert abs(metrics['per_class'][chord]['f1'] - value) < 1e-10
        if n and chord != 'unknown':
            f1.append(value)
    assert abs(sum(f1) / len(f1) - metrics['macro_f1_present_chords']) < 1e-10


def check(root):
    root = Path(root)
    receipt = json.loads((root / 'artifacts.json').read_text())
    for name, digest in receipt['checkpoints'].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    results = json.loads((root / 'results.json').read_text()); predictions = json.loads((root / 'predictions.json').read_text())
    for stage, ledgers in predictions.items():
        for key, records in ledgers.items():
            recount(records, results[stage]['benchmarks'][key])
        for instructor in ('fresh_instructor', 'repeated_instructor'):
            if instructor + '_holds' not in ledgers:
                continue
            assert len(ledgers[instructor + '_holds']) == 16
            assert Counter(r['truth'] for r in ledgers[instructor + '_holds']) == dict.fromkeys(LABELS[:-1], 2)
            for prefix in (instructor, 'video_development'):
                frames = defaultdict(list)
                for row in ledgers[prefix + '_frames']:
                    frames[row['hold_id']].append(row['probabilities'])
                for row in ledgers[prefix + '_holds']:
                    members = frames[row['hold_id']]
                    mean = [sum(p[i] for p in members) / len(members) for i in range(9)]
                    assert row['samples'] == len(members)
                    assert max(abs(a - b) for a, b in zip(mean, row['probabilities'])) < 1e-6
            score = results[stage]['benchmarks'][instructor + '_holds']
            passed = score['correct'] >= 12 and all(score['per_class'][c]['correct'] >= 1 for c in LABELS[:-1])
            flag = 'fresh_eight_chord_pilot_target_passed' if instructor == 'fresh_instructor' else 'eight_chord_development_target_passed'
            assert passed == results[stage][flag]
    print(root.name + ': every checkpoint, class/confusion/F1/count and saved decision verified')


if __name__ == '__main__':
    check('results/eight_chord_neural_2026_11_09')
    second = Path('results/eight_chord_broad_2026_11_09')
    if (second / 'results.json').exists():
        check(second)
    teachers = Path('results/eight_chord_teachers_2026_11_09')
    if (teachers / 'results.json').exists():
        receipt = json.loads((teachers / 'model_receipt.json').read_text())
        assert hashlib.sha256((teachers / 'model.npz').read_bytes()).hexdigest() == receipt['sha256']
        check(teachers)
    centered = Path('results/eight_chord_centered_2026_11_09')
    if (centered / 'results.json').exists():
        check(centered)
    if (centered / 'marty_results.json').exists():
        results = json.loads((centered / 'marty_results.json').read_text())
        ledgers = json.loads((centered / 'marty_predictions.json').read_text())
        freeze = json.loads((centered / 'marty_freeze.json').read_text())
        assert hashlib.sha256((centered / 'marty_inputs.json').read_bytes()).hexdigest() == freeze['input_receipt_sha256']
        for stage, records in ledgers.items():
            checkpoint = (teachers if stage == 'model7_control' else centered) / 'finetuned.pt'
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == results[stage]['model_sha256'] == freeze['models'][stage]
            for key, rows in records.items():
                recount(rows, results[stage][key])
            assert Counter(r['truth'] for r in records['windows']) == dict.fromkeys(LABELS[:-1], 2)
            groups = defaultdict(list)
            for row in records['frames']:
                groups[row['hold_id']].append(row['probabilities'])
            for row in records['windows']:
                members = groups[row['hold_id']]
                mean = [sum(p[i] for p in members) / len(members) for i in range(9)]
                assert row['samples'] == len(members) == 2
                assert max(abs(a - b) for a, b in zip(mean, row['probabilities'])) < 1e-6
            score = results[stage]['windows']
            passed = score['correct'] >= 12 and all(score['per_class'][c]['correct'] >= 1 for c in LABELS[:-1])
            assert passed == results[stage]['pilot_target_passed']
        print('Marty new-source comparison: every saved probability, group, confusion matrix and decision verified')
