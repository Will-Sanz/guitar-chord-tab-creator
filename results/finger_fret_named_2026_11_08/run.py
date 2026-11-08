"""Freeze the identified-marker head on validation, then score all fixed inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import finger_fret_chords as chords
import finger_fret_named as named
from finger_fret_geometry import BoardCalibration, fret_position, track_board
from finger_fret_pose import point_counts, scores
from supervised_model import sha256

ROOT, BASE = named.ROOT, named.BASE


def save(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2) + '\n')


def tensor_digest(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode()); digest.update(value.cpu().numpy().tobytes())
    return digest.hexdigest()


def calibrate(data, base_data):
    import torch
    if (ROOT / 'selection.json').exists():
        raise FileExistsError('Named selection already frozen')
    # Correct audit wording without changing a weight, target, split, or prediction.
    payload = torch.load(ROOT / 'pose.pt', map_location='cpu', weights_only=True)
    original = sha256(ROOT / 'pose.pt'); before = tensor_digest(payload['state_dict'])
    warning = 'Finger rows inferred from a provisional 12-photo audit: 10 training and 2 validation photos; no test-score feedback.'
    provenance = json.loads((Path(data) / 'provenance.json').read_text()); provenance['warning'] = warning
    (Path(data) / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    if payload['metadata']['data']['warning'] != warning:
        payload['metadata']['data'] = provenance
        payload['metadata']['audit_wording_correction'] = {'original_checkpoint_sha256': original, 'state_digest': before,
            'correction': 'Original metadata called all 12 reviewed examples training photos; actual split is 10 train / 2 validation.'}
        torch.save(payload, ROOT / 'pose.pt')
        assert tensor_digest(torch.load(ROOT / 'pose.pt', map_location='cpu', weights_only=True)['state_dict']) == before
    images, points, valid, rows, provenance = named.load(data, base_data)
    predictor = named.NamedPredictor(ROOT / 'pose.pt'); torch.set_num_threads(2)
    ti = np.array([i for i, row in enumerate(rows) if row['split'] == 'train'])
    vi = np.array([i for i, row in enumerate(rows) if row['split'] == 'valid'])
    maps, availability = named.infer(predictor.model, images[vi])
    predicted = named.decode(maps, availability, predictor.metadata['thresholds'], predictor.metadata['fret_distance'])
    xs, oks, training_rows, weights, ledger = [], [], [], [], []
    for i in ti:
        if rows[i]['chord'] is None:
            continue
        p, v = points[i], valid[i]
        variants = [v[:4, 0].copy()]
        for j in np.flatnonzero(v[:4, 0]):
            mask = v[:4, 0].copy(); mask[j] = False
            if mask.sum() >= 2:
                variants.append(mask)
        values = [named.features(p[:4, 0], mask, p[4, v[4]], p[5:, 0], v[5:, 0]) for mask in variants]
        usable = [(x, ok) for x, ok in values if ok]
        for x, ok in usable:
            xs.append(x); oks.append(ok); training_rows.append(rows[i]); weights.append(1 / len(usable))
        ledger.append({'image': rows[i]['image'], 'usable_views': len(usable), 'original_weight': 1 if usable else 0})
    x, ok = named.tables(points[vi], valid[vi], predicted)
    reference = json.loads((BASE / 'rgb_validation.json').read_text())['metrics']['per_class']
    floors = {label: reference[label]['recall'] for label in ('G', 'D')}
    state, head_metadata = chords.fit(np.stack(xs), np.array(oks), training_rows, x, ok, [rows[i] for i in vi],
        ROOT / 'geometry_chords.npz', architecture=named.HEAD_ARCHITECTURE, sample_weights=np.array(weights), minimum_recall=floors)
    truth = [chords.LABELS.index(rows[i]['chord']) if rows[i]['chord'] in chords.LABELS[:3] else 3 for i in vi]
    comparison = {}
    for condition, predictions, auto in [('annotated_points_annotated_references', None, False),
                                        ('predicted_points_annotated_references', predicted, False),
                                        ('predicted_points_predicted_references', predicted, True)]:
        x, ok = named.tables(points[vi], valid[vi], predictions, auto)
        y, _ = chords.predict(x, ok, state)
        comparison[condition] = {**chords.metrics(truth, y), 'geometry_available': int(ok.sum()), 'frames': len(ok)}
    save('head_selection.json', head_metadata); save('head_training_views.json', ledger)
    save('data_provenance.json', provenance)
    result = {'pose_sha256': sha256(ROOT / 'pose.pt'), 'head_sha256': sha256(ROOT / 'geometry_chords.npz'),
              'selected_pose_epoch': predictor.metadata['selected_epoch'], 'validation_pose': predictor.metadata['validation'],
              'validation_chords': comparison, 'head_guard_passed': head_metadata['guard_passed'], 'validation_G_D_floors': floors,
              'head_training_originals': sum(bool(r['usable_views']) for r in ledger), 'head_training_views': len(xs),
              'test_scores_inspected_during_selection': False, 'code_sha256': sha256(__file__)}
    save('selection.json', result); print(json.dumps(result), flush=True)


def diagnostics(predicted, points, valid):
    result = named.localization(predicted, points, valid)
    anonymous = np.zeros(3, int); strict = np.zeros(3, int); strict_frames = 0
    six = 0; six_total = 0
    for pred, p, v in zip(predicted, points, valid):
        anonymous += point_counts(pred['fingers'][pred['finger_valid'], :2], p[:4, 0][v[:4, 0]], 5)
        if v[5:, 0].all():
            six_total += 1
            six += bool(pred['string_valid'].all() and (np.linalg.norm(pred['strings'][:, :2] - p[5:, 0], axis=1) <= 3).all())
            strict_frames += 1
            gap = float(np.median(np.linalg.norm(np.diff(p[5:, 0], axis=0), axis=1)))
            for j in range(4):
                called, truth = pred['finger_valid'][j], v[j, 0]
                tp = int(called and truth and np.linalg.norm(pred['fingers'][j, :2] - p[j, 0]) <= gap / 4)
                strict += [tp, int(called) - tp, int(truth) - tp]
    result['anonymous_finger_locations'] = scores(anonymous)
    result['identified_fingers_quarter_string_gap'] = {**scores(strict), 'scorable_frames': strict_frames}
    result['all_six_identified_strings'] = {'correct_frames': int(six), 'scorable_frames': six_total, 'recall': six / max(six_total, 1)}
    return result


def score(data, base_data, work):
    import torch
    if (ROOT / 'test_results.json').exists():
        raise FileExistsError('Named test already scored')
    frozen = json.loads((ROOT / 'selection.json').read_text())
    assert sha256(ROOT / 'pose.pt') == frozen['pose_sha256'] and sha256(ROOT / 'geometry_chords.npz') == frozen['head_sha256']
    images, points, valid, rows, _ = named.load(data, base_data)
    ids = np.array([i for i, row in enumerate(rows) if row['split'] == 'test'])
    predictor = named.NamedPredictor(ROOT / 'pose.pt'); torch.set_num_threads(4)
    maps, availability = named.infer(predictor.model, images[ids])
    predicted = named.decode(maps, availability, predictor.metadata['thresholds'], predictor.metadata['fret_distance'])
    state, _ = chords.load(ROOT / 'geometry_chords.npz')
    truth = [chords.LABELS.index(rows[i]['chord']) if rows[i]['chord'] in chords.LABELS[:3] else 3 for i in ids]
    result = {'frames': len(ids), 'pose': diagnostics(predicted, points[ids], valid[ids]), 'chords': {},
        'warning': 'Same 25 scene-grouped photos; C1/G2/D2 targets, unknown people. Row identities are provisional; contacts are unverified.'}
    ledger = []
    for condition, predictions, auto in [('annotated_points_annotated_references', None, False),
                                        ('predicted_points_annotated_references', predicted, False),
                                        ('predicted_points_predicted_references', predicted, True)]:
        x, ok = named.tables(points[ids], valid[ids], predictions, auto)
        y, probability = chords.predict(x, ok, state)
        result['chords'][condition] = {**chords.metrics(truth, y), 'geometry_available': int(ok.sum()), 'frames': len(ok)}
        ledger.extend({'image': rows[i]['image'], 'truth': chords.LABELS[truth[j]], 'condition': condition,
                       'prediction': chords.LABELS[y[j]], 'geometry_available': bool(ok[j]), 'probabilities': probability[j].tolist()}
                      for j, i in enumerate(ids))
    save('test_predictions.json', ledger); save('test_results.json', result)
    existing(work)
    print(json.dumps(result), flush=True)


def existing(work):
    import torch
    work = Path(work); torch.set_num_threads(4)
    predictor = named.NamedPredictor(ROOT / 'pose.pt'); state, _ = chords.load(ROOT / 'geometry_chords.npz')
    rows = json.loads((BASE / 'feasibility_selection.json').read_text()); seed = json.loads((BASE / 'manual_geometry.json').read_text())['12']
    reference = cv2.imread(str(work / 'feasibility_frames/12.png'), 0)
    initial = BoardCalibration(np.asarray(seed['intersections']), seed['far_fret'])
    ledger = []
    for i, row in enumerate(rows):
        bgr = cv2.imread(str(work / 'feasibility_frames' / f'{i:02d}.png')); h, w = bgr.shape[:2]
        a, b, c, d = row['hand_roi']; box = [int(a*w), int(b*h), int(c*w), int(d*h)]; x0, y0, x1, y1 = box
        p = predictor.predict_rgb(bgr[y0:y1, x0:x1, ::-1].copy())
        scale = max(y1-y0, x1-x0) / 128
        x, ok = named.features(p['fingers'][:, :2]/scale, p['finger_valid'], p['frets'][:, :2]/scale, p['strings'][:, :2]/scale, p['string_valid'])
        y, probability = chords.predict(x[None], [ok], state)
        record = {'index': i, 'hold_id': row['hold_id'], 'instructor_id': row['instructor_id'], 'truth': row['chord'],
                  'crop_xyxy': box, 'png_sha256': sha256(work / 'feasibility_frames' / f'{i:02d}.png'),
                  'prediction': chords.LABELS[y[0]], 'probabilities': probability[0].tolist(), 'geometry_available': bool(ok),
                  'points': {key: value.tolist() for key, value in p.items()}, 'string_reference_support': int(p['string_valid'].sum())}
        if 12 <= i < 21:
            tracked, tracking = track_board(reference, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), initial, seed['tracking_polygon'])
            record['tracking'] = tracking
            if tracked is not None:
                board = BoardCalibration(tracked.intersections - [x0, y0], tracked.far_fret)
                frets = board.project(np.c_[fret_position(np.arange(1, 4)), np.zeros(3)], board.to_image)
                x, ok = named.features(p['fingers'][:, :2]/scale, p['finger_valid'], frets/scale, board.intersections[:, 0]/scale, np.ones(6, bool))
                y, probability = chords.predict(x[None], [ok], state)
                record.update(calibrated_prediction=chords.LABELS[y[0]], calibrated_probabilities=probability[0].tolist(),
                              tracked_intersections=tracked.intersections.tolist())
                record['physical_candidates'] = {name: board.candidates(point[:2], 6) for name, point, usable in zip(named.FINGERS, p['fingers'], p['finger_valid']) if usable}
        ledger.append(record)
    truth = [chords.LABELS.index(row['truth']) for row in ledger]
    calibrated = [chords.LABELS.index(row.get('calibrated_prediction', 'unknown')) for row in ledger]
    result = {'frames': len(ledger), 'predicted_references': chords.metrics(truth, [chords.LABELS.index(r['prediction']) for r in ledger]),
              'calibrated_all_frames': chords.metrics(truth, calibrated), 'calibrated_closeup_subset': chords.metrics(truth[12:21], calibrated[12:21]),
              'tracked_calibration_frames': sum('tracked_intersections' in r for r in ledger),
              'warning': 'Design footage; baseline has trained on these instructors. All unknowns remain; physical contacts are unverified.'}
    save('existing_predictions.json', ledger); save('existing_results.json', result)
    source = cv2.imread(str(work / 'feasibility_frames/18.png')); x0, y0, x1, y1 = ledger[18]['crop_xyxy']; timings = []
    scale = max(y1-y0, x1-x0) / 128
    for i in range(110):
        start = time.perf_counter()
        tracked, _ = track_board(reference, cv2.cvtColor(source, cv2.COLOR_BGR2GRAY), initial, seed['tracking_polygon'])
        p = predictor.predict_rgb(source[y0:y1, x0:x1, ::-1].copy())
        if tracked is not None:
            board = BoardCalibration(tracked.intersections - [x0, y0], 3)
            frets = board.project(np.c_[fret_position(np.arange(1, 4)), np.zeros(3)], board.to_image)
            x, ok = named.features(p['fingers'][:, :2]/scale, p['finger_valid'], frets/scale, board.intersections[:, 0]/scale, np.ones(6, bool))
            chords.predict(x[None], [ok], state)
            for point, usable in zip(p['fingers'], p['finger_valid']):
                if usable: board.candidates(point[:2], 6)
        if i >= 10: timings.append((time.perf_counter() - start) * 1000)
    save('latency.json', {'iterations': 100, 'warmup': 10, 'median_ms': float(np.median(timings)), 'p95_ms': float(np.percentile(timings, 95)),
                         'threads': torch.get_num_threads(), 'torch': torch.__version__, 'platform': platform.platform(),
                         'includes': 'Grayscale, board tracking/RANSAC, ROI conversion/letterbox, named U-Net, subpixel markers, semantic features/head and physical candidate mapping',
                         'excludes': 'Camera/video capture, hand detection, calibration startup and temporal smoothing; not capture-to-decision latency.'})
    save('artifacts.json', {'pose_sha256': sha256(ROOT / 'pose.pt'), 'head_sha256': sha256(ROOT / 'geometry_chords.npz'),
                            'code_sha256': sha256('finger_fret_named.py'), 'runner_sha256': sha256(__file__),
                            'parameters': sum(p.numel() for p in predictor.model.parameters())})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('calibrate', 'score', 'existing'))
    parser.add_argument('--data', default='scratch/finger_fret_20261108/prepared_named')
    parser.add_argument('--base-data', default='scratch/finger_fret_20261108/prepared')
    parser.add_argument('--work', default='scratch/finger_fret_20261108')
    parser.add_argument('--output', default=str(ROOT))
    args = parser.parse_args()
    ROOT = Path(args.output)
    if args.command == 'calibrate': calibrate(args.data, args.base_data)
    elif args.command == 'score': score(args.data, args.base_data, args.work)
    else: existing(args.work)
