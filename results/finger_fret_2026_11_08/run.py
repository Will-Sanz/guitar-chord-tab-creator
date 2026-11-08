"""Validation calibration first; held-out scoring requires its frozen decision."""
import argparse
import json
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import finger_fret_chords as chords
from finger_fret_geometry import BoardCalibration, fret_position, track_board
from finger_fret_pose import (CHANNELS, LIMITS, TOLERANCES, FingerFretPredictor, infer_maps,
                              load_data, peaks, point_counts, scores)
from supervised_model import ChordPredictor, sha256

ROOT = Path(__file__).resolve().parent


def save(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2) + '\n')


def extract(maps, metadata):
    return [[peaks(m[c], metadata['thresholds'][c], LIMITS[c], metadata.get('peak_distances', [4, 4, 4])[c])[:, :2]
             for c in range(3)] for m in maps]


def pose_scores(predictions, points, valid):
    result = {}
    for c, name in enumerate(CHANNELS):
        count = np.zeros(3, int)
        for p, q, mask in zip(predictions, points, valid):
            if mask[c].any():
                count += point_counts(p[c], q[c, mask[c]], TOLERANCES[c])
        result[name] = scores(count)
    strict = np.zeros(3, int); strict_frames = 0; six_hits = 0; six_frames = 0
    for p, q, mask in zip(predictions, points, valid):
        if mask[2].sum() == 6:
            six_frames += 1
            gap = float(np.median(np.linalg.norm(np.diff(q[2, mask[2]], axis=0), axis=1)))
            strict += point_counts(p[0], q[0, mask[0]], gap / 4); strict_frames += 1
            six_hits += point_counts(p[2], q[2, mask[2]], 3)[0] == 6
    result['fingers_quarter_string_gap'] = {**scores(strict), 'scorable_frames': strict_frames,
        'warning': 'Localization only, on photos with six annotated string references; not press accuracy.'}
    result['all_six_strings'] = {'correct_frames': int(six_hits), 'scorable_frames': six_frames,
                                'recall': six_hits / max(six_frames, 1)}
    return result


def feature_table(points, valid, predicted=None, predicted_references=False):
    features, available = [], []
    for i, (p, mask) in enumerate(zip(points, valid)):
        gt = [p[c, mask[c]] for c in range(3)]
        if predicted is None:
            finger, fret, string = gt
        elif not predicted_references:
            finger, fret, string = predicted[i][0], gt[1], gt[2]
        else:
            finger, fret, string = predicted[i]
            # One supplied physical ordering direction; no annotated grid coordinates are supplied here.
            if len(gt[2]) >= 2:
                direction = gt[2][-1] - gt[2][0]
                string = string[np.argsort(string @ direction)]
            else:
                string = string[:0]
        x, ok = chords.geometry_features(finger, fret, string)
        features.append(x); available.append(ok)
    return np.stack(features), np.array(available)


def calibrate(data):
    import torch
    if (ROOT / 'selection.json').exists():
        raise FileExistsError('The selection is frozen; do not overwrite it after scoring')
    images, points, valid, rows, provenance = load_data(data)
    vi = np.array([i for i, r in enumerate(rows) if r['split'] == 'valid'])
    ti = np.array([i for i, r in enumerate(rows) if r['split'] == 'train'])
    records = []; payloads = []
    for initialization in ('random_init', 'assignment_init'):
        path = ROOT / initialization / 'pose.pt'
        predictor = FingerFretPredictor(path)
        maps = infer_maps(predictor.model, images[vi])
        thresholds, distances, metrics = [], [], {}
        for c, name in enumerate(CHANNELS):
            choices = []
            for distance in (1, 2, 4):
                for threshold in (.15, .3, .5, .7):
                    count = np.zeros(3, int)
                    for m, p, mask in zip(maps[:, c], points[vi, c], valid[vi, c]):
                        if mask.any():
                            count += point_counts(peaks(m, threshold, LIMITS[c], distance)[:, :2], p[mask], TOLERANCES[c])
                    metric = scores(count)
                    choices.append((metric['f1'], metric['precision'], threshold, distance, metric))
            _, _, threshold, distance, metric = max(choices, key=lambda v: v[:4])
            thresholds.append(threshold); distances.append(distance); metrics[name] = metric
        payload = torch.load(path, map_location='cpu', weights_only=True)
        meta = payload['metadata']
        meta.update(training_selection_validation=meta['validation'], training_thresholds=meta['thresholds'],
                    validation=metrics, thresholds=thresholds, peak_distances=distances,
                    original_checkpoint_sha256=sha256(path), decoder_calibration='Validation only: threshold and peak separation')
        record = {'initialization': initialization, 'selected_epoch': meta['selected_epoch'],
                  'original_checkpoint_sha256': sha256(path), 'thresholds': thresholds, 'peak_distances': distances,
                  'training_selection_validation': meta['training_selection_validation'], 'validation': metrics,
                  'mean_validation_f1': float(np.mean([v['f1'] for v in metrics.values()]))}
        records.append(record); payloads.append(payload)
    best = max(range(2), key=lambda i: (records[i]['mean_validation_f1'], records[i]['initialization'] == 'assignment_init'))
    torch.save(payloads[best], ROOT / 'selected_pose.pt')
    model = FingerFretPredictor(ROOT / 'selected_pose.pt')
    predicted = extract(infer_maps(model.model, images[vi]), model.metadata)
    train_x, train_ok = feature_table(points[ti], valid[ti])
    val_x, val_ok = feature_table(points[vi], valid[vi], predicted)
    state, meta = chords.fit(train_x, train_ok, [rows[i] for i in ti], val_x, val_ok, [rows[i] for i in vi], ROOT / 'geometry_chords.npz')
    truth = [chords.LABELS.index(rows[i]['chord']) if rows[i]['chord'] in chords.LABELS[:3] else 3 for i in vi]
    val_comparison = {}
    for condition, prediction, auto in [('annotated_points_annotated_references', None, False),
                                        ('predicted_points_annotated_references', predicted, False),
                                        ('predicted_points_predicted_references_with_supplied_order', predicted, True)]:
        x, ok = feature_table(points[vi], valid[vi], prediction, auto)
        pred, _ = chords.predict(x, ok, state)
        val_comparison[condition] = {**chords.metrics(truth, pred), 'geometry_available': int(ok.sum()), 'frames': len(ok)}
    result = {'data': provenance, 'pose_candidates': records, 'selected_initialization': records[best]['initialization'],
              'selected_pose_sha256': sha256(ROOT / 'selected_pose.pt'), 'semantic_head_sha256': sha256(ROOT / 'geometry_chords.npz'),
              'validation_pose': pose_scores(predicted, points[vi], valid[vi]), 'validation_chords': val_comparison,
              'chord_selection': meta['selected'], 'training_geometry_available': int(train_ok.sum()),
              'test_scored_at_selection': False, 'code_sha256': sha256(__file__)}
    save('selection.json', result)
    print(json.dumps(result), flush=True)


def score(data, work):
    import torch
    if (ROOT / 'test_results.json').exists():
        raise FileExistsError('Test already scored; retain its results')
    frozen = json.loads((ROOT / 'selection.json').read_text())
    if sha256(ROOT / 'selected_pose.pt') != frozen['selected_pose_sha256'] or sha256(ROOT / 'geometry_chords.npz') != frozen['semantic_head_sha256']:
        raise ValueError('Selected models changed after validation')
    images, points, valid, rows, provenance = load_data(data)
    if provenance != frozen['data']:
        raise ValueError('Different scoring data')
    ids = np.array([i for i, r in enumerate(rows) if r['split'] == 'test'])
    result = {'test_frames': len(ids), 'scene_groups': len({rows[i]['scene_group'] for i in ids}), 'pose': {},
              'warning': 'Small scene-grouped photo test, unknown person identities. Not a new blind video/person test.'}
    for candidate in frozen['pose_candidates']:
        name = candidate['initialization']; path = ROOT / name / 'pose.pt'
        if sha256(path) != candidate['original_checkpoint_sha256']:
            raise ValueError('Candidate checkpoint changed')
        predictor = FingerFretPredictor(path)
        maps = infer_maps(predictor.model, images[ids])
        metadata = {**predictor.metadata, 'thresholds': candidate['thresholds'], 'peak_distances': candidate['peak_distances']}
        result['pose'][name] = pose_scores(extract(maps, metadata), points[ids], valid[ids])
    predictor = FingerFretPredictor(ROOT / 'selected_pose.pt')
    predicted = extract(infer_maps(predictor.model, images[ids]), predictor.metadata)
    state, _ = chords.load(ROOT / 'geometry_chords.npz')
    truth = [chords.LABELS.index(rows[i]['chord']) if rows[i]['chord'] in chords.LABELS[:3] else 3 for i in ids]
    result['chords'] = {}; ledger = []
    for condition, prediction, auto in [('annotated_points_annotated_references', None, False),
                                        ('predicted_points_annotated_references', predicted, False),
                                        ('predicted_points_predicted_references_with_supplied_order', predicted, True)]:
        x, ok = feature_table(points[ids], valid[ids], prediction, auto)
        pred, probability = chords.predict(x, ok, state)
        result['chords'][condition] = {**chords.metrics(truth, pred), 'geometry_available': int(ok.sum()), 'frames': len(ok)}
        ledger.extend({'image': rows[i]['image'], 'scene_group': rows[i]['scene_group'], 'truth': chords.LABELS[truth[j]],
                       'condition': condition, 'prediction': chords.LABELS[pred[j]], 'geometry_available': bool(ok[j]),
                       'probabilities': probability[j].tolist()} for j, i in enumerate(ids))
    save('test_predictions.json', ledger)
    save('test_results.json', result)
    existing(work, ROOT)


def existing(work, output):
    import torch
    output = Path(output)

    def save(name, value):
        (output / name).write_text(json.dumps(value, indent=2) + '\n')

    predictor = FingerFretPredictor(output / 'selected_pose.pt')
    state, _ = chords.load(output / 'geometry_chords.npz')

    # Existing-source frames were selected before training; keep every frame/unknown.
    work = Path(work); holds = json.loads((ROOT / 'feasibility_selection.json').read_text())
    rgb_model = ChordPredictor('results/ta_feedback_2026_11_08/selected_rgb.pt')
    old_ledger = []; manual = json.loads((ROOT / 'manual_geometry.json').read_text())
    reference_gray = cv2.imread(str(work / 'feasibility_frames/12.png'), 0)
    seed = manual['12']; seed_board = BoardCalibration(np.asarray(seed['intersections']), seed['far_fret'])
    for j, row in enumerate(holds):
        bgr = cv2.imread(str(work / 'feasibility_frames' / f'{j:02d}.png'))
        if bgr is None:
            raise ValueError('Missing original feasibility frame')
        h, w = bgr.shape[:2]
        a, b, c, d = row['hand_roi']; box = [int(a * w), int(b * h), int(c * w), int(d * h)]
        x0, y0, x1, y1 = box; crop = bgr[y0:y1, x0:x1]; rgb = crop[..., ::-1].copy()
        p = predictor.predict_rgb(rgb)
        # These three reviewed fixed views have physical low E above high E in image coordinates.
        string = p['strings'][np.argsort(p['strings'][:, 1]), :2]
        x, ok = chords.geometry_features(p['fingers'][:, :2], p['frets'][:, :2], string)
        label, probability = chords.predict(x[None], [ok], state)
        rgb_label, rgb_score, _ = rgb_model.predict_bgr(crop)
        record = {'index': j, 'hold_id': row['hold_id'], 'instructor_id': row['instructor_id'], 'truth': row['chord'],
                  'seconds': row['seconds'], 'png_sha256': sha256(work / 'feasibility_frames' / f'{j:02d}.png'),
                  'crop_xyxy': box, 'image_shape': list(bgr.shape), 'predicted_points': {k: v.tolist() for k, v in p.items()},
                  'semantic_prediction': chords.LABELS[label[0]], 'semantic_probabilities': probability[0].tolist(),
                  'geometry_available': bool(ok), 'rgb_prediction': rgb_label, 'rgb_score': rgb_score}
        calibrated = None
        if 12 <= j < 21:
            calibrated, tracking = track_board(reference_gray, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), seed_board, seed['tracking_polygon'])
            record['board_tracking'] = tracking
        if calibrated is not None:
            intersections = calibrated.intersections - [x0, y0]
            board = BoardCalibration(intersections, calibrated.far_fret)
            frets = board.project(np.c_[fret_position(np.arange(1, board.far_fret + 1)), np.zeros(board.far_fret)], board.to_image)
            x, ok = chords.geometry_features(p['fingers'][:, :2], frets, intersections[:, 0])
            label, probability = chords.predict(x[None], [ok], state)
            record['manual_board_assisted_prediction'] = chords.LABELS[label[0]]
            record['manual_board_assisted_probabilities'] = probability[0].tolist()
            record['tracked_intersections'] = calibrated.intersections.tolist()
            record['physical_candidates'] = [board.candidates(point[:2], 6) for point in p['fingers']]
        old_ledger.append(record)
    truth = [chords.LABELS.index(r['truth']) for r in old_ledger]
    result = {'frames': len(old_ledger), 'semantic': chords.metrics(truth, [chords.LABELS.index(r['semantic_prediction']) for r in old_ledger]),
              'rgb': chords.metrics(truth, [chords.LABELS.index(r['rgb_prediction']) for r in old_ledger]),
              'geometry_available': sum(r['geometry_available'] for r in old_ledger),
              'warning': 'Design footage; old RGB training instructors, excluded from new pose/head training. Not the old 30-hold external test. No verified physical contact GT.'}
    assisted = [chords.LABELS.index(r.get('manual_board_assisted_prediction', 'unknown')) for r in old_ledger]
    result['calibrated_board_all_frames'] = chords.metrics(truth, assisted)
    result['calibrated_board_subset'] = chords.metrics(truth[12:21], assisted[12:21])
    result['calibrated_board_frames'] = sum('tracked_intersections' in r for r in old_ledger)
    save('existing_predictions.json', old_ledger); save('existing_results.json', result)

    sample = old_ledger[18]; source = cv2.imread(str(work / 'feasibility_frames/18.png'))
    x0, y0, x1, y1 = sample['crop_xyxy']
    timings = []
    for i in range(110):
        start = time.perf_counter()
        calibrated, _ = track_board(reference_gray, cv2.cvtColor(source, cv2.COLOR_BGR2GRAY), seed_board, seed['tracking_polygon'])
        p = predictor.predict_rgb(source[y0:y1, x0:x1, ::-1].copy())
        if calibrated is not None:
            board = BoardCalibration(calibrated.intersections - [x0, y0], calibrated.far_fret)
            frets = board.project(np.c_[fret_position(np.arange(1, 4)), np.zeros(3)], board.to_image)
            x, ok = chords.geometry_features(p['fingers'][:, :2], frets, board.intersections[:, 0])
            chords.predict(x[None], [ok], state)
            for point in p['fingers']:
                board.candidates(point[:2], 6)
        if i >= 10:
            timings.append((time.perf_counter() - start) * 1000)
    rgb_timings = []
    for i in range(110):
        start = time.perf_counter(); rgb_model.predict_bgr(source[y0:y1, x0:x1])
        if i >= 10:
            rgb_timings.append((time.perf_counter() - start) * 1000)
    save('latency.json', {'iterations': 100, 'warmup': 10, 'median_ms': float(np.median(timings)),
                         'p95_ms': float(np.percentile(timings, 95)), 'max_ms': float(max(timings)),
                         'torch': torch.__version__, 'threads': torch.get_num_threads(), 'platform': platform.platform(),
                         'rgb_reference_median_ms': float(np.median(rgb_timings)), 'rgb_reference_p95_ms': float(np.percentile(rgb_timings, 95)),
                         'includes': 'Frame grayscale conversion, board feature tracking/RANSAC, ROI color conversion/letterbox, U-Net, peak decoding, calibrated geometry/head and candidate mapping',
                         'excludes': 'Video/camera capture, hand detection, calibration startup and temporal smoothing; not capture-to-decision latency.'})
    save('artifacts.json', {'pose_sha256': sha256(output / 'selected_pose.pt'), 'semantic_head_sha256': sha256(output / 'geometry_chords.npz'),
                            'pose_code_sha256': sha256('finger_fret_pose.py'), 'geometry_code_sha256': sha256('finger_fret_geometry.py'),
                            'chord_code_sha256': sha256('finger_fret_chords.py'), 'runner_sha256': sha256(__file__),
                            'parameters': sum(p.numel() for p in predictor.model.parameters()), 'numpy': np.__version__, 'opencv': cv2.__version__})
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('calibrate', 'score', 'existing'))
    parser.add_argument('--data', default='scratch/finger_fret_20261108/prepared')
    parser.add_argument('--work', default='scratch/finger_fret_20261108')
    args = parser.parse_args()
    if args.command == 'calibrate':
        calibrate(args.data)
    elif args.command == 'score':
        score(args.data, args.work)
    else:
        existing(args.work, ROOT)
