"""Fixed context/hand-selection coverage experiment; run extract, audit, then score."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from core import knn, metrics, UNKNOWN
from online_experiment import LABELS, check_source, validate_protocol
from vision import make_detector, features

VARIANTS = ('broad_control', 'full_frame_roi_selected', 'padded_broad_roi_selected')
PALM = [0, 5, 9, 13, 17]


def eligible_hands(hands, detection_roi, reference_roi, shape):
    h, w = shape[:2]
    left, top, right, bottom = np.array(detection_roi) * [w, h, w, h]
    left, top, right, bottom = map(int, (left, top, right, bottom))
    eligible = []
    for hand in hands:
        center = np.array([[hand[i].x, hand[i].y] for i in PALM]).mean(axis=0)
        x = (left + center[0] * (right - left)) / w
        y = (top + center[1] * (bottom - top)) / h
        a, b, c, d = reference_roi
        if a <= x <= c and b <= y <= d:
            eligible.append(hand)
    return eligible


class SelectionAudit:
    def __init__(self, detector, detection_roi, reference_roi, shape, filtered):
        self.detector = detector
        self.detection_roi = detection_roi
        self.reference_roi = reference_roi
        self.shape = shape
        self.filtered = filtered
        self.raw = 0
        self.eligible = 0

    def detect(self, image):
        result = self.detector.detect(image)
        self.raw = len(result.hand_landmarks)
        hands = eligible_hands(result.hand_landmarks, self.detection_roi, self.reference_roi, self.shape) if self.filtered else result.hand_landmarks
        self.eligible = len(hands)
        return SimpleNamespace(hand_landmarks=hands)


def selection_self_check():
    def hand(x, y, radius):
        return [SimpleNamespace(x=x + radius * (-1 if i % 2 else 1), y=y, z=0.) for i in range(21)]
    unrelated = hand(.15, .5, .12)
    fretting = hand(.7, .5, .01)
    assert eligible_hands([unrelated, fretting], (0, 0, 1, 1), (.5, .2, .9, .8), (100, 100, 3)) == [fretting]
    translated = hand(.5, .5, .01)
    assert eligible_hands([translated], (.4, .2, .8, .8), (.55, .3, .7, .7), (100, 100, 3)) == [translated]
    assert eligible_hands([unrelated], (0, 0, 1, 1), (.5, .2, .9, .8), (100, 100, 3)) == []


def load_frozen():
    procedure = json.loads((OUT / 'procedure.json').read_text())
    for name in ('protocol', 'manifest', 'model'):
        assert hashlib.sha256((ROOT / procedure[name]).read_bytes()).hexdigest() == procedure[name + '_sha256']
    protocol = json.loads((ROOT / procedure['protocol']).read_text())
    reference = json.loads((ROOT / 'results/online_pilot_v5/metrics.json').read_text())
    assert protocol == reference['protocol'] and protocol.get('valid_for_evaluation') is not False
    validate_protocol(protocol['intervals'])
    rows = json.loads((ROOT / procedure['manifest']).read_text())
    assert Counter(r['split'] for r in rows) == {'train': 72, 'valid': 40}
    sources = {s['video']: s for s in protocol['online_sources'] + protocol['local_sources']}
    hashes = {name: check_source(ROOT / name, sources[name]) for name in reference['source_sha256']}
    assert hashes == reference['source_sha256']
    return procedure, rows, hashes


def extract_context():
    if (OUT / 'raw_manifest.json').exists():
        raise FileExistsError('Extraction has already been recorded')
    procedure, rows, hashes = load_frozen()
    selection_self_check()
    x = np.full((3, len(rows), 63), np.nan, np.float32)
    audit = []
    representatives = {}
    with make_detector(video=False) as detector:
        cap = None
        current = None
        try:
            for i, row in enumerate(rows):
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
                a, b, c, d = row['broad_roi']
                padx, pady = .25 * (c - a), .25 * (d - b)
                padded = (max(0., a - padx), max(0., b - pady), min(1., c + padx), min(1., d + pady))
                for j, (name, roi) in enumerate(zip(VARIANTS, (row['broad_roi'], (0, 0, 1, 1), padded))):
                    wrapped = SelectionAudit(detector, roi, row['broad_roi'], frame.shape, name != 'broad_control')
                    value = features(frame, wrapped, roi=roi)
                    usable = value is not None
                    if usable:
                        x[j, i] = value[0]
                        assert np.isfinite(x[j, i]).all() and abs(float(np.linalg.norm(x[j, i])) - 1) < 1e-4
                    h, w = frame.shape[:2]
                    palm = None if value is None else (value[2][PALM].mean(axis=0) / [w, h]).tolist()
                    audit.append({**row, 'sample_index': i, 'variant': name, 'detection_roi': list(roi),
                                  'raw_hands': wrapped.raw, 'eligible_hands': wrapped.eligible,
                                  'usable_landmark': usable, 'selected_palm_xy': palm,
                                  'landmark_pixels': None if value is None else value[2].tolist()})
                    key = (row['creator_group'], row['chord'], name)
                    if key not in representatives or (usable and not representatives[key]['usable']):
                        image = frame[int(b*h):int(d*h), int(a*w):int(c*w)].copy()
                        if value is not None:
                            for px, py in value[2]:
                                cv2.circle(image, (int(px-a*w), int(py-b*h)), 5, (0, 0, 255), -1)
                        factor = min(290/image.shape[1], 150/image.shape[0])
                        image = cv2.resize(image, (round(image.shape[1]*factor), round(image.shape[0]*factor)))
                        representatives[key] = {'image': image, 'usable': usable, 'seconds': row['seconds']}
                if i % 20 == 0:
                    print(f'Processed {i+1}/{len(rows)} unchanged samples in three fixed contexts', flush=True)
        finally:
            if cap is not None:
                cap.release()
    coverage = {name: defaultdict(lambda: {'total': 0, 'raw_detected': 0, 'eligible': 0, 'usable': 0}) for name in VARIANTS}
    creator_coverage = {name: defaultdict(lambda: {'total': 0, 'raw_detected': 0, 'eligible': 0, 'usable': 0}) for name in VARIANTS}
    for row in audit:
        for group in (coverage[row['variant']][row['split']+'/'+row['chord']], creator_coverage[row['variant']][row['creator_group']+'/'+row['chord']]):
            group['total'] += 1
            group['raw_detected'] += int(row['raw_hands'] > 0)
            group['eligible'] += int(row['eligible_hands'] > 0)
            group['usable'] += int(row['usable_landmark'])
    old = json.loads((ROOT / 'results/landmark_video_diagnostic/metrics.json').read_text())['coverage_by_split_class']
    for key, counts in old.items():
        assert all(coverage['broad_control'][key][field] == count for field, count in counts.items()), key
    gallery = np.full((9*190, 900, 3), 246, np.uint8)
    rownum = 0
    for creator in ('andy_stocks', 'will_sanz', 'tony_valley'):
        for chord in LABELS:
            for j, name in enumerate(VARIANTS):
                rep = representatives[(creator, chord, name)]
                image = rep['image']
                y, left = rownum*190+32, j*300+(300-image.shape[1])//2
                gallery[y:y+image.shape[0],left:left+image.shape[1]] = image
                title = f'{creator} {chord} {"hand" if rep["usable"] else "MISS"} {rep["seconds"]:.2f}s'
                cv2.putText(gallery, title, (j*300+4,rownum*190+22),0,.39,(0,0,0),1)
            rownum += 1
    assert cv2.imwrite(str(OUT / 'hand_selection_audit.jpg'), gallery)
    np.savez_compressed(OUT / 'landmarks.npz', x=x)
    (OUT / 'raw_manifest.json').write_text(json.dumps(audit,indent=2)+'\n')
    summary = {'procedure': procedure, 'source_sha256': hashes, 'variant_order': list(VARIANTS),
               'gallery_columns': list(VARIANTS), 'coverage_by_split_class': coverage,
               'coverage_by_creator_class': creator_coverage, 'selection_self_check_passed': True,
               'broad_control_matches_prior_coverage': True, 'test_evaluated': False}
    (OUT / 'coverage.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(coverage,indent=2),flush=True)


def score_context():
    if (OUT / 'metrics.json').exists():
        raise FileExistsError('Scores have already been recorded')
    _, rows, _ = load_frozen()
    coverage = json.loads((OUT / 'coverage.json').read_text())
    x = np.load(OUT / 'landmarks.npz',allow_pickle=False)['x']
    assert x.shape == (3,112,63)
    valid = [i for i,row in enumerate(rows) if row['split']=='valid']
    scores = {}
    predictions_rows = []
    for j,name in enumerate(VARIANTS):
        train = [i for i,row in enumerate(rows) if row['split']=='train' and np.isfinite(x[j,i]).all()]
        missing = sorted(set(LABELS)-{rows[i]['chord'] for i in train})
        if missing:
            scores[name] = {'classification_skipped':True,'missing_training_classes':missing}
            continue
        train_x = x[j,train]
        train_y = np.array([rows[i]['chord'] for i in train])
        predicted = [UNKNOWN if not np.isfinite(x[j,i]).all() else knn(train_x,train_y,x[j,i],3)[0] for i in valid]
        assert len(predicted)==40
        score = metrics([rows[i]['chord'] for i in valid],predicted,labels=LABELS)
        score['per_class_recall'] = {label: score['confusion_matrix'][k][k]/sum(score['confusion_matrix'][k]) for k,label in enumerate(LABELS)}
        grouped = {}
        for i,pred in zip(valid,predicted):
            row = rows[i]
            group = grouped.setdefault(row['source_group'],{'truth':row['chord'],'predictions':[]})
            assert group['truth']==row['chord']
            group['predictions'].append(pred)
            predictions_rows.append([name,row['video'],row['source_group'],row['seconds'],row['chord'],pred])
        for group in grouped.values():
            group['majority_prediction'] = Counter(group['predictions']).most_common(1)[0][0]
        score['sources'] = grouped
        score['source_majority_accuracy'] = sum(v['truth']==v['majority_prediction'] for v in grouped.values())/len(grouped)
        score['classification_skipped'] = False
        score['detected_training_frames'] = len(train)
        score['validation_misses'] = predicted.count(UNKNOWN)
        scores[name] = score
    with (OUT / 'predictions.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['variant','video','source_group','seconds','truth','prediction'])
        writer.writerows(predictions_rows)
    result = {'coverage':coverage,'scores':scores,'test_evaluated':False}
    (OUT / 'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(scores,indent=2),flush=True)


if __name__=='__main__':
    if sys.argv[1:] == ['score']:
        score_context()
    elif not sys.argv[1:]:
        extract_context()
    else:
        raise SystemExit('Run without arguments for coverage; audit images, then run with score')
