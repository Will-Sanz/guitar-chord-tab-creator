"""Independent standard-library recount of the eight-chord prediction ledgers."""
from collections import Counter
import hashlib
import json
from pathlib import Path

LABELS = ('G', 'C', 'D', 'A', 'E', 'Em', 'Am', 'Dm', 'unknown')


def check(root):
    root = Path(root)
    result = json.loads((root / 'results.json').read_text())
    ledger = json.loads((root / 'predictions.json').read_text())
    receipt = json.loads((root / 'model_receipt.json').read_text())
    digest = hashlib.sha256((root / 'model.npz').read_bytes()).hexdigest()
    assert receipt['sha256'] == result['model_sha256'] == digest
    for key, rows in ledger.items():
        reported = result['benchmarks'][key]
        matrix = [[0] * 9 for _ in LABELS]
        for row in rows:
            matrix[LABELS.index(row['truth'])][LABELS.index(row['prediction'])] += 1
        assert matrix == reported['confusion_matrix']
        assert len(rows) == reported['n']
        assert sum(r['truth'] == r['prediction'] for r in rows) == reported['correct']
        assert sum(r['prediction'] == 'unknown' for r in rows) == reported['unknown_calls']
        f1 = []
        for i, chord in enumerate(LABELS):
            count = sum(matrix[i]); correct = matrix[i][i]
            denominator = count + sum(row[i] for row in matrix)
            value = 2 * correct / denominator if denominator else 0.
            assert reported['per_class'][chord]['total'] == count
            assert reported['per_class'][chord]['correct'] == correct
            assert abs(reported['per_class'][chord]['f1'] - value) < 1e-12
            if count and chord != 'unknown':
                f1.append(value)
        assert abs(sum(f1) / len(f1) - reported['macro_f1_present_chords']) < 1e-12
    assert len(ledger['tutorial_original']) == 30
    assert len(ledger['tutorial_filtered']) == 15
    assert Counter(r['truth'] for r in ledger['tutorial_filtered']) == dict.fromkeys(('C', 'G', 'D'), 5)
    assert not any(r['excluded_source'] for r in ledger['tutorial_filtered'])
    assert ledger['tutorial_filtered'] == [r for r in ledger['tutorial_original'] if not r['excluded_source']]
    print(root.name + ': model hash and every reported class/confusion/count/F1 verified')


if __name__ == '__main__':
    check('results/basic_chords_2026_11_09')
    second = Path('results/basic_chords_rgb_2026_11_09')
    if (second / 'results.json').exists():
        check(second)
