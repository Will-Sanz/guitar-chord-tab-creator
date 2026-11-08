"""Recalculate metrics and selection from CSV using only the standard library."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = ('C', 'G', 'D')


def read(name):
    return json.loads((HERE / name).read_text())


def calculate(rows):
    matrix = [[0] * 4 for _ in LABELS]
    for actual, predicted in rows:
        matrix[LABELS.index(actual)][(*LABELS, 'unknown').index(predicted)] += 1
    n = len(rows); correct = sum(matrix[i][i] for i in range(3)); f1 = []
    for i in range(3):
        denominator = sum(matrix[i]) + sum(row[i] for row in matrix)
        f1.append(2 * matrix[i][i] / denominator if denominator else 0.)
    return {'n': n, 'accuracy': correct / n, 'macro_f1': sum(f1)/3, 'confusion_matrix': matrix,
            'coverage': 1 - sum(row[3] for row in matrix)/n}


def parse(row):
    values = [float(row['p_' + c]) for c in LABELS]
    assert all(math.isfinite(v) and 0 <= v <= 1 for v in values) and abs(sum(values) - 1) < 1e-5
    assert row['available'] in ('True', 'False')
    return values, row['available'] == 'True'


def recalculate(rows, manifest):
    frames, holds = [], defaultdict(list)
    for row in rows:
        truth = manifest[row['frame_id']]['chord']; values, available = parse(row)
        assert truth == row.get('truth', row.get('chord'))
        pred = LABELS[max(range(3), key=lambda i: values[i])] if available else 'unknown'
        if 'prediction' in row:
            assert row['prediction'] == pred
        frames.append((truth, pred))
        holds[manifest[row['frame_id']]['hold_id']].append((truth, values, available))
    combined = []
    for values in holds.values():
        assert len({v[0] for v in values}) == 1
        good = [v[1] for v in values if v[2]]
        total = [sum(v[i] for v in good) for i in range(3)]
        pred = LABELS[max(range(3), key=lambda i: total[i])] if good else 'unknown'
        combined.append((values[0][0], pred))
    return {'frame': calculate(frames), 'hold': calculate(combined)}


def compare(actual, recorded):
    for level in ('frame', 'hold'):
        for key in ('n', 'confusion_matrix'):
            assert actual[level][key] == recorded[level][key], (level, key)
        for key in ('accuracy', 'macro_f1', 'coverage'):
            assert abs(actual[level][key] - recorded[level][key]) < 1e-9, (level, key)


def main():
    manifest = {r['frame_id']: r for r in read('chord_manifest.json')}
    with (HERE / 'chord_fit/cv_predictions.csv').open() as f:
        cv = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in cv:
        record = manifest[row['frame_id']]
        assert record['split'] == 'train' and record['view'] == 0 and record['instructor_id'] == row['fold']
        groups[row['variant'], int(row['epoch'])].append(row)
    selection = read('chord_fit/selection.json'); computed = {}
    for variant, record in selection.items():
        computed[variant] = {}
        for epoch, score in record['cv'].items():
            actual = recalculate(groups[variant, int(epoch)], manifest)
            compare(actual, score); computed[variant][int(epoch)] = actual
        best = max(computed[variant], key=lambda e: (computed[variant][e]['hold']['macro_f1'], -e))
        assert best == record['epoch']
    best = max(selection, key=lambda v: computed[v][selection[v]['epoch']]['hold']['macro_f1'])
    assert best == read('chord_fit/selected.json')['variant']
    with (HERE / 'score/predictions.csv').open() as f:
        scored = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in scored:
        assert manifest[row['frame_id']]['split'] != 'train'
        groups[row['variant'], row['split']].append(row)
    recalculated = {}
    for variant, splits in read('score/metrics.json').items():
        recalculated[variant] = {}
        for split, recorded in splits.items():
            actual = recalculate(groups[variant, split], manifest)
            compare(actual, recorded); recalculated[variant][split] = actual
    report = {'status': 'passed', 'selected_variant': best, 'cv_prediction_rows': len(cv),
              'evaluation_prediction_rows': len(scored), 'metrics': recalculated}
    (HERE / 'metric_recalculation.json').write_text(json.dumps(report, indent=2) + '\n')
    print('All CSV metrics, missing-detection errors, epochs and candidate selection independently agree.')


if __name__ == '__main__': main()
