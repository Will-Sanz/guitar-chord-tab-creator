"""One frozen MobileNet benchmark; procedure.json was written before scoring."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import csv
import argparse
import hashlib
import json
from collections import Counter

import cv2
import numpy as np
from PIL import Image
from sklearn.svm import LinearSVC
import sklearn
import PIL

from core import knn, metrics
import online_experiment as online
from predict import crop_roi

RECORDED = Path(__file__).resolve().parent
MODEL = ROOT / 'scratch/pretrained_visual/mobilenetv2-12.onnx'


def preprocess(crop):
    if crop.ndim != 3 or crop.shape[2] != 3 or not crop.size:
        raise ValueError('Need a nonempty BGR crop')
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    factor = 256 / min(h, w)
    image = Image.fromarray(rgb).resize((round(w * factor), round(h * factor)), Image.Resampling.BILINEAR)
    rgb = np.asarray(image)
    y, x = rgb.shape[0] // 2 - 112, rgb.shape[1] // 2 - 112
    rgb = rgb[y:y + 224, x:x + 224]
    z = rgb.astype(np.float32) / 255.
    z = (z - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
    tensor = np.ascontiguousarray(z.transpose(2, 0, 1)[None])
    assert tensor.shape == (1, 3, 224, 224) and np.isfinite(tensor).all()
    return tensor, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def feature(net, crop):
    z, visible = preprocess(crop)
    net.setInput(z)
    value = net.forward('464')
    assert value.shape == (1, 1280) and np.isfinite(value).all()
    value = value[0].copy()
    norm = np.linalg.norm(value)
    assert norm > 1e-8
    value /= norm
    assert abs(np.linalg.norm(value) - 1) < 1e-5
    return value, visible


def scored(samples, indices, predictions):
    truth = [samples[i]['chord'] for i in indices]
    result = metrics(truth, predictions, labels=online.LABELS)
    grouped = {}
    for i, pred in zip(indices, predictions):
        row = samples[i]
        group = grouped.setdefault(row['source_group'], {'truth': row['chord'], 'predicted': []})
        assert group['truth'] == row['chord']
        group['predicted'].append(pred)
    result['sources'] = [{'source_group': k, 'truth': g['truth'],
                          'majority_prediction': Counter(g['predicted']).most_common(1)[0][0]}
                         for k, g in grouped.items()]
    result['source_majority_accuracy'] = sum(r['truth'] == r['majority_prediction'] for r in result['sources']) / len(grouped)
    matrix = result['confusion_matrix']
    result['per_class_recall'] = {label: matrix[i][i] / sum(matrix[i]) for i, label in enumerate(online.LABELS)}
    result['predicted_counts'] = dict(Counter(predictions))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    OUT = args.output
    if OUT.exists():
        raise FileExistsError('Choose a new output directory; recorded results are never overwritten')
    audit_dir = ROOT / 'scratch/pretrained_visual/audits'
    audit_id = hashlib.sha256(str(OUT.resolve()).encode()).hexdigest()[:10]
    audit_path = audit_dir / f'{OUT.name}_{audit_id}.jpg'
    if audit_path.exists():
        raise FileExistsError('Choose a new output directory; its audit image already exists')
    procedure = json.loads((RECORDED / 'procedure.json').read_text())
    protocol_path = ROOT / procedure['protocol_file']
    assert hashlib.sha256(protocol_path.read_bytes()).hexdigest() == procedure['protocol_sha256']
    protocol = json.loads(protocol_path.read_text())
    online.validate_protocol(protocol['intervals'])
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == procedure['model']['sha256']
    used = {r['video'] for r in protocol['intervals']}
    hashes = {s['video']: online.check_source(ROOT / s['video'], s)
              for s in protocol['online_sources'] + protocol['local_sources'] if s['video'] in used}
    assert set(hashes) == used
    previous = json.loads((ROOT / 'results/online_pilot_v5/metrics.json').read_text())
    assert hashes == previous['source_sha256']
    samples, old_features, _ = online.extract(protocol['intervals'])
    old_samples = json.loads((ROOT / 'results/online_pilot_v5/sample_manifest.json').read_text())
    assert samples == old_samples
    old_results = {}
    all_predictions = {}
    for name, values in old_features.items():
        result, pred = online.evaluate(samples, values)
        assert result == previous['results'][name], name
        old_results[name] = result
        all_predictions[name] = pred
    train = np.array([i for i, r in enumerate(samples) if r['split'] == 'train'])
    valid = np.array([i for i, r in enumerate(samples) if r['split'] == 'valid'])
    assert len(train) == 72 and len(valid) == 40
    labels = np.array([r['chord'] for r in samples])
    net = cv2.dnn.readNetFromONNX(str(MODEL))
    blank, _ = feature(net, np.zeros((64, 64, 3), np.uint8))
    known = np.zeros((10, 10, 3), np.uint8); known[:] = [0, 0, 255]
    tensor, _ = preprocess(known)
    np.testing.assert_allclose(tensor[0, :, 0, 0], (np.float32([1, 0, 0]) - [.485, .456, .406]) / [.229, .224, .225], rtol=1e-6)
    values = {'hand': [], 'background': []}
    input_hashes = []
    audits = []
    last_video, cap = None, None
    try:
        for i, row in enumerate(samples):
            if last_video != row['video']:
                if cap is not None: cap.release()
                cap = cv2.VideoCapture(str(ROOT / row['video']))
                assert cap.isOpened()
                last_video = row['video']
            cap.set(cv2.CAP_PROP_POS_MSEC, row['seconds'] * 1000)
            ok, frame = cap.read(); assert ok
            audit = []
            for kind, roi in [('hand', 'tight_roi'), ('background', 'background_roi')]:
                crop = crop_roi(frame, row[roi])[0]
                vector, visible = feature(net, crop)
                values[kind].append(vector)
                input_hashes.append({'sample': i, 'kind': kind, 'visible_rgb_sha256': hashlib.sha256(visible[:, :, ::-1].tobytes()).hexdigest()})
                audit.append(visible)
            if i == 0:
                assert np.linalg.norm(values['hand'][0] - blank) > .01
            if i == 0 or samples[i - 1]['video'] != row['video'] or samples[i - 1]['chord'] != row['chord']:
                audits.append((row, audit))
    finally:
        if cap is not None: cap.release()
    results = {}
    neighbors = {}
    OUT.mkdir(parents=True)
    for kind, items in values.items():
        x = np.asarray(items, np.float32)
        assert x.shape == (112, 1280) and np.isfinite(x).all()
        np.savez_compressed(OUT / (kind + '_features.npz'), x=x, y=labels, train_indices=train, valid_indices=valid)
        preds = [knn(x[train], labels[train], x[i], 3)[0] for i in valid]
        name = 'mobilenet_' + kind + '_3nn'
        results[name] = scored(samples, valid, preds); all_predictions[name] = preds
        nearest = []
        for i in valid:
            distances = np.linalg.norm(x[train] - x[i], axis=1)
            ids = np.argsort(distances, kind='stable')[:3]
            nearest.append({'valid_video': samples[i]['video'], 'seconds': samples[i]['seconds'], 'truth': labels[i],
                            'neighbors': [{'video': samples[train[j]]['video'], 'seconds': samples[train[j]]['seconds'],
                                           'label': labels[train[j]], 'distance': float(distances[j])} for j in ids]})
        neighbors[kind] = nearest
        svm = LinearSVC(C=1., dual='auto', max_iter=10000, tol=1e-4, random_state=0)
        svm.fit(x[train], labels[train])
        preds = svm.predict(x[valid]).tolist()
        name = 'mobilenet_' + kind + '_linear_svm'
        results[name] = scored(samples, valid, preds); all_predictions[name] = preds
    summary = {'procedure': procedure, 'counts': {'train': 72, 'valid': 40}, 'source_sha256': hashes,
               'old_controls_reproduced_exactly': True, 'old_controls': old_results,
               'results': results, 'opencv_version': cv2.__version__, 'sklearn_version': sklearn.__version__,
               'pillow_version': PIL.__version__, 'numpy_version': np.__version__,
               'tests': ['protocol/model/video hashes verified', 'old samples and controls exact', 'RGB preprocessing values',
                         'finite tensor and 1280-D features', 'unit feature norms', 'blank versus actual image differs'],
               'reserved_footage_accessed': False, 'model_finetuned': False}
    (OUT / 'metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
    (OUT / 'nearest_neighbors.json').write_text(json.dumps(neighbors, indent=2) + '\n')
    (OUT / 'sample_manifest.json').write_text(json.dumps(samples, indent=2) + '\n')
    (OUT / 'model_input_hashes.json').write_text(json.dumps(input_hashes, indent=2) + '\n')
    with (OUT / 'predictions.csv').open('w', newline='') as f:
        fields = ['video', 'source_group', 'seconds', 'truth'] + list(all_predictions)
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for j, i in enumerate(valid):
            row = samples[i]
            writer.writerow({'video': row['video'], 'source_group': row['source_group'], 'seconds': row['seconds'],
                             'truth': row['chord'], **{k: v[j] for k, v in all_predictions.items()}})
    canvas = np.full((len(audits) * 250, 460, 3), 245, np.uint8)
    for i, (row, images) in enumerate(audits):
        cv2.putText(canvas, f'{row["split"]} {row["chord"]}: model hand / background', (5, i*250 + 20), 0, .45, (0, 0, 0), 1)
        for j, image in enumerate(images):
            canvas[i*250+25:i*250+249,j*230:j*230+224] = image
    audit_dir.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(audit_path), canvas)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
