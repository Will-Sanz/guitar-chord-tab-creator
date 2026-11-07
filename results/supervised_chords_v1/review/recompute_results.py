"""Independent audit of saved predictions; imports no project scoring functions."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

LABELS = ('C', 'G', 'D')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metric(truth, predicted):
    matrix = [[0] * 4 for _ in LABELS]
    for actual, guess in zip(truth, predicted):
        matrix[LABELS.index(actual)][(*LABELS, 'unknown').index(guess)] += 1
    f1, recalls = {}, {}
    for i, name in enumerate(LABELS):
        actual = sum(matrix[i]); guessed = sum(row[i] for row in matrix)
        f1[name] = 2 * matrix[i][i] / (actual + guessed) if actual + guessed else 0.
        recalls[name] = matrix[i][i] / actual if actual else None
    return dict(n=len(truth), accuracy=sum(matrix[i][i] for i in range(3)) / len(truth),
                macro_f1=sum(f1.values()) / 3, labels=list(LABELS),
                prediction_columns=[*LABELS, 'unknown'], confusion_matrix=matrix,
                per_class_f1=f1, recall=recalls,
                unknown_count=predicted.count('unknown'), coverage=1-predicted.count('unknown')/len(truth))


def compare(expected, actual, path='root'):
    if isinstance(expected, dict):
        assert set(expected) == set(actual), (path, set(expected), set(actual))
        for key in expected: compare(expected[key], actual[key], path + '.' + str(key))
    elif isinstance(expected, list):
        assert len(expected) == len(actual), path
        for i, (a, b) in enumerate(zip(expected, actual)): compare(a, b, path + '.' + str(i))
    elif isinstance(expected, float):
        assert math.isclose(expected, actual, rel_tol=0, abs_tol=1e-12), (path, expected, actual)
    else:
        assert expected == actual, (path, expected, actual)


def classify(row):
    return LABELS[max(range(3), key=lambda i: float(row['p_' + LABELS[i]]))]


def reports(rows):
    groups = defaultdict(list)
    for row in rows: groups[row['hold_id']].append(row)
    holds = []
    for values in groups.values():
        means = {c: sum(float(r['p_' + c]) for r in values) / len(values) for c in LABELS}
        holds.append({**values[0], 'prediction': max(LABELS, key=lambda c: means[c])})
    def one(values): return metric([r['chord'] for r in values], [r['prediction'] for r in values])
    result = dict(frame=one(rows), hold=one(holds))
    for field in ('instructor_id', 'source_id'):
        result[field] = {key: dict(frame=one([r for r in rows if r[field] == key]),
                                  hold=one([r for r in holds if r[field] == key]))
                         for key in sorted({r[field] for r in rows})}
    return result


def validate(predictions, manifest, expected_ids, cv=False):
    assert len(predictions) == len(expected_ids)
    assert {r['frame_id'] for r in predictions} == expected_ids
    for r in predictions:
        original = manifest[r['frame_id']]
        for field in ('hold_id', 'instructor_id', 'source_id', 'setup_id', 'chord', 'split'):
            assert r[field] == original[field], (r['frame_id'], field)
        assert abs(float(r['seconds']) - original['seconds']) < 1e-9
        p = [float(r['p_' + c]) for c in LABELS]
        assert all(math.isfinite(x) and 0 <= x <= 1 for x in p)
        assert abs(sum(p) - 1) < 1e-5
        assert r['prediction'] == classify(r)
        if cv: assert r['fold'] == r['instructor_id'] and r['split'] == 'train'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--score', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    assert metric(list(LABELS), list(LABELS))['macro_f1'] == 1.
    assert metric(list(LABELS), ['C', 'C', 'C'])['macro_f1'] == 1 / 6
    manifest = {r['frame_id']: r for r in json.loads(args.manifest.read_text())}
    meta = json.loads((args.fit / 'run_metadata.json').read_text())
    assert meta['manifest_sha256'] == digest(args.manifest)
    artifacts = json.loads((args.fit / 'artifacts.json').read_text())
    for name, value in artifacts['checkpoint_sha256'].items(): assert digest(args.fit / name) == value
    selection = json.loads((args.fit / 'selection.json').read_text())
    cv = defaultdict(list)
    with (args.fit / 'cv_predictions.csv').open() as f:
        for row in csv.DictReader(f): cv[row['method'], int(row['epoch'])].append(row)
    train_ids = {key for key, row in manifest.items() if row['split'] == 'train'}
    cv_scores = {}
    for (method, epoch), rows in cv.items():
        validate(rows, manifest, train_ids, cv=True)
        kind, stage = method.split('_')
        computed = reports(rows)
        compare(selection[kind][stage + '_cv'][str(epoch)], computed)
        cv_scores.setdefault(method, {})[epoch] = computed['hold']['macro_f1']
    for method, scores in cv_scores.items():
        kind, stage = method.split('_')
        chosen = max(scores, key=lambda e: (scores[e], -e))
        assert chosen == selection[kind][stage + '_epoch']
    provenance = json.loads((args.score / 'provenance.json').read_text())
    assert provenance['manifest_sha256'] == digest(args.manifest)
    assert provenance['fit_metadata_sha256'] == digest(args.fit / 'run_metadata.json')
    expected = {key for key, row in manifest.items() if row['split'] == provenance['split']}
    predictions = defaultdict(list)
    with (args.score / 'predictions.csv').open() as f:
        for row in csv.DictReader(f): predictions[row['method']].append(row)
    saved = json.loads((args.score / 'metrics.json').read_text())
    assert set(saved) == set(predictions)
    computed = {}
    for method, rows in predictions.items():
        validate(rows, manifest, expected)
        computed[method] = reports(rows)
        compare(saved[method], computed[method])
    record = dict(reviewer='Independent reviewer; no scoring implementation imported',
                  status='All saved metrics, row identities and internal checkpoint selections independently reproduced',
                  split=provenance['split'], seed=meta['seed'], prediction_rows=sum(map(len, predictions.values())),
                  cv_macro_f1=cv_scores, results=computed,
                  sha256={str(p): digest(p) for p in (args.manifest, args.fit/'run_metadata.json', args.fit/'selection.json',
                          args.fit/'cv_predictions.csv', args.score/'predictions.csv', args.score/'metrics.json', Path(__file__))})
    args.output.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({method: value['hold'] for method, value in computed.items()}, indent=2))


if __name__ == '__main__': main()
