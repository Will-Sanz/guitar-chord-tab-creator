"""One coverage-first reuse of the existing hand-landmark module, no tuning."""
from collections import Counter, defaultdict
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
from core import knn, metrics, UNKNOWN
from online_experiment import check_source, validate_protocol, LABELS
from vision import make_detector, features


class DetectionAudit:
    """Record raw coverage while existing vision.features handles extraction."""
    def __init__(self, detector):
        self.detector = detector
        self.hand_count = 0

    def detect(self, image):
        result = self.detector.detect(image)
        self.hand_count = len(result.hand_landmarks)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new result directory')
    procedure = json.loads(Path(__file__).with_name('procedure.json').read_text())
    for name, key in [('protocol', 'protocol_sha256'), ('sample_manifest', 'sample_manifest_sha256'), ('asset', 'asset_sha256')]:
        assert hashlib.sha256((ROOT / procedure[name]).read_bytes()).hexdigest() == procedure[key], name
    protocol = json.loads((ROOT / procedure['protocol']).read_text())
    reference = json.loads((ROOT / 'results/online_pilot_v5/metrics.json').read_text())
    assert protocol == reference['protocol']
    assert protocol.get('valid_for_evaluation') is not False
    validate_protocol(protocol['intervals'])
    rows = json.loads((ROOT / procedure['sample_manifest']).read_text())
    assert len(rows) == 112 and Counter(r['split'] for r in rows) == {'train': 72, 'valid': 40}
    sources = {s['video']: s for s in protocol['online_sources'] + protocol['local_sources']}
    used = {r['video'] for r in rows}
    assert used == set(reference['source_sha256'])
    hashes = {name: check_source(ROOT / name, sources[name]) for name in used}
    assert hashes == reference['source_sha256']
    values = []
    audit = []
    with make_detector(video=False) as detector:
        audited = DetectionAudit(detector)
        cap = None
        current = None
        try:
            for index, row in enumerate(rows):
                if row['video'] != current:
                    if cap is not None:
                        cap.release()
                    current = row['video']
                    cap = cv2.VideoCapture(str(ROOT / current))
                    if not cap.isOpened():
                        raise ValueError(f'Cannot open {current}')
                cap.set(cv2.CAP_PROP_POS_MSEC, row['seconds'] * 1000)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f'Cannot decode {current} at {row["seconds"]}')
                value = features(frame, audited, roi=row['broad_roi'])
                landmark = None if value is None else value[0]
                if landmark is not None:
                    assert landmark.shape == (63,) and np.isfinite(landmark).all()
                    assert abs(float(np.linalg.norm(landmark)) - 1) < 1e-4
                assert landmark is None or audited.hand_count > 0
                values.append(landmark)
                audit.append({**row, 'raw_hand_count': audited.hand_count,
                              'usable_landmark': landmark is not None,
                              'selected_landmark_pixels': None if value is None else value[2].tolist()})
                if index % 20 == 0:
                    print(f'Processed {index + 1}/{len(rows)} samples', flush=True)
        finally:
            if cap is not None:
                cap.release()
    coverage = defaultdict(lambda: {'total': 0, 'raw_detected': 0, 'usable': 0})
    by_creator = defaultdict(lambda: {'total': 0, 'raw_detected': 0, 'usable': 0})
    for row in audit:
        for group in (coverage[row['split'] + '/' + row['chord']], by_creator[row['creator_group'] + '/' + row['chord']]):
            group['total'] += 1
            group['raw_detected'] += int(row['raw_hand_count'] > 0)
            group['usable'] += int(row['usable_landmark'])
    train = [i for i, r in enumerate(rows) if r['split'] == 'train' and values[i] is not None]
    valid = [i for i, r in enumerate(rows) if r['split'] == 'valid']
    train_labels = {rows[i]['chord'] for i in train}
    predictions = None
    score = None
    grouped = {}
    if train_labels == set(LABELS):
        x = np.asarray([values[i] for i in train])
        y = np.asarray([rows[i]['chord'] for i in train])
        predictions = [UNKNOWN if values[i] is None else knn(x, y, values[i], 3)[0] for i in valid]
        assert len(predictions) == 40
        score = metrics([rows[i]['chord'] for i in valid], predictions, labels=LABELS)
        for i, pred in zip(valid, predictions):
            row = rows[i]
            key = row['source_group']
            group = grouped.setdefault(key, {'truth': row['chord'], 'predictions': []})
            assert group['truth'] == row['chord']
            group['predictions'].append(pred)
        for group in grouped.values():
            group['majority_prediction'] = Counter(group['predictions']).most_common(1)[0][0]
        score['sources'] = grouped
        score['source_majority_accuracy'] = sum(v['truth'] == v['majority_prediction'] for v in grouped.values()) / len(grouped)
    result = {'procedure': procedure, 'source_sha256': hashes, 'coverage_by_split_class': dict(coverage),
              'coverage_by_creator_class': dict(by_creator), 'detected_training_frames': len(train),
              'missing_training_classes': sorted(set(LABELS) - train_labels),
              'classification_skipped': predictions is None,
              'classification_skip_reason': None if predictions is not None else 'Not every training class has a usable landmark detection',
              'validation_metrics_all_40_frames': score,
              'raw_detector_misses': sum(r['raw_hand_count'] == 0 for r in audit),
              'feature_validation_failures_after_detection': sum(r['raw_hand_count'] > 0 and not r['usable_landmark'] for r in audit),
              'test_evaluated': False}
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    (out / 'sample_manifest.json').write_text(json.dumps(audit, indent=2) + '\n')
    if predictions is not None:
        with (out / 'predictions.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['video', 'source_group', 'seconds', 'truth', 'raw_hand_count', 'usable_landmark', 'prediction'])
            for i, pred in zip(valid, predictions):
                row = audit[i]
                writer.writerow([row['video'], row['source_group'], row['seconds'], row['chord'], row['raw_hand_count'], row['usable_landmark'], pred])
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
