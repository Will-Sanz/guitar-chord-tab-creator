"""One fixed linear-SVM comparison on the frozen HOG video benchmark."""
from collections import Counter
import copy
import csv
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from core import metrics
from online_experiment import LABELS, check_source, extract, validate_protocol


def fit_predict(features, rows):
    train = [i for i, row in enumerate(rows) if row['split'] == 'train']
    valid = [i for i, row in enumerate(rows) if row['split'] == 'valid']
    assert train and valid and not set(train) & set(valid)
    y = np.int32([LABELS.index(rows[i]['chord']) for i in train])
    assert set(y.tolist()) == set(range(3))
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setC(1.)
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 1000, 1e-6))
    assert svm.train(np.float32(features[train]), cv2.ml.ROW_SAMPLE, y)
    _, encoded = svm.predict(np.float32(features[valid]))
    return [LABELS[int(label)] for label in encoded.reshape(-1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new result directory')
    procedure = json.loads(Path(__file__).with_name('procedure.json').read_text())
    for name in ('protocol', 'sample_manifest', 'reference_metrics'):
        assert hashlib.sha256((ROOT / procedure[name]).read_bytes()).hexdigest() == procedure[name + '_sha256']
    protocol = json.loads((ROOT / procedure['protocol']).read_text())
    reference = json.loads((ROOT / procedure['reference_metrics']).read_text())
    assert protocol == reference['protocol'] and protocol.get('valid_for_evaluation') is not False
    assert protocol['hog'] is True and protocol.get('alignment') is None
    validate_protocol(protocol['intervals'])
    sources = {s['video']: s for s in protocol['online_sources'] + protocol['local_sources']}
    hashes = {name: check_source(ROOT / name, sources[name]) for name in reference['source_sha256']}
    assert hashes == reference['source_sha256']
    # Verify the fixed classifier on three separated synthetic clusters first.
    synthetic = np.float32([[0, 0], [.1, .1], [5, 0], [5.1, .1], [0, 5], [.1, 5.1],
                            [.05, .05], [5.05, .05], [.05, 5.05]])
    fixture = [{'split': 'train', 'chord': chord} for chord in ('G', 'G', 'C', 'C', 'D', 'D')]
    fixture += [{'split': 'valid', 'chord': chord} for chord in LABELS]
    assert fit_predict(synthetic, fixture) == list(LABELS)
    samples, descriptors, _ = extract(protocol['intervals'], hog=True)
    saved_samples = json.loads((ROOT / procedure['sample_manifest']).read_text())
    assert samples == saved_samples
    assert Counter(r['split'] for r in samples) == {'train': 72, 'valid': 40}
    x = descriptors['tight_hog']
    assert x.shape == (112, 1764) and np.isfinite(x).all()
    predictions = fit_predict(x, samples)
    changed_truth = copy.deepcopy(samples)
    for row in changed_truth:
        if row['split'] == 'valid':
            row['chord'] = LABELS[(LABELS.index(row['chord']) + 1) % 3]
    assert predictions == fit_predict(x, changed_truth)
    valid = [row for row in samples if row['split'] == 'valid']
    assert len(predictions) == len(valid) == 40
    score = metrics([r['chord'] for r in valid], predictions, labels=LABELS)
    score['per_class_recall'] = {label: score['confusion_matrix'][i][i] / sum(score['confusion_matrix'][i])
                                 for i, label in enumerate(LABELS)}
    grouped = {}
    for row, pred in zip(valid, predictions):
        group = grouped.setdefault(row['source_group'], {'truth': row['chord'], 'predictions': []})
        assert group['truth'] == row['chord']
        group['predictions'].append(pred)
    for group in grouped.values():
        group['majority_prediction'] = Counter(group['predictions']).most_common(1)[0][0]
    score['sources'] = grouped
    score['source_majority_accuracy'] = sum(v['truth'] == v['majority_prediction'] for v in grouped.values()) / len(grouped)
    result = {'procedure': procedure, 'source_sha256': hashes, 'counts': {'train': 72, 'valid': 40},
              'hog_descriptor_shape': list(x.shape), 'opencv_version': cv2.__version__,
              'numpy_version': np.__version__, 'self_checks_passed': ['synthetic_three_classes', 'validation_truth_invariance'],
              'linear_svm': score, 'reference_hog_knn': reference['results']['tight_hog'], 'test_evaluated': False}
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    (out / 'sample_manifest.json').write_text(json.dumps(samples, indent=2) + '\n')
    with (out / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['video', 'source_group', 'seconds', 'truth', 'linear_hog_prediction'])
        for row, pred in zip(valid, predictions):
            writer.writerow([row['video'], row['source_group'], row['seconds'], row['chord'], pred])
    print(json.dumps(score, indent=2), flush=True)


if __name__ == '__main__':
    main()
