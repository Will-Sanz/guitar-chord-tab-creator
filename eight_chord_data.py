"""Read released frame-boundary annotations and extract grouped, text-free video holds."""
from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile
import cv2
import numpy as np
from basic_chords import LABELS
from predict import crop_roi
from supervised_model import prepare_rgb, sha256

SOURCE = Path('scratch/eight_chord_videos_20261109')
WORK = Path('scratch/eight_chord_neural_20261109')
NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
VIDEO_ROI = (.65, .37, .97, .81)


def frame_labels(path):
    with zipfile.ZipFile(path) as source:
        strings = [''.join(e.itertext()) for e in ET.fromstring(source.read('xl/sharedStrings.xml')).findall('m:si', NS)] if 'xl/sharedStrings.xml' in source.namelist() else []
        values = []
        for row in ET.fromstring(source.read('xl/worksheets/sheet1.xml')).findall('.//m:row', NS):
            cells = {}
            for cell in row.findall('m:c', NS):
                value = cell.find('m:v', NS)
                text = '' if value is None else value.text
                if cell.get('t') == 's':
                    text = strings[int(text)]
                elif cell.get('t') == 'inlineStr':
                    text = ''.join(cell.find('m:is', NS).itertext())
                cells[''.join(c for c in cell.get('r', '') if c.isalpha())] = text
            if cells:
                frame = float(cells['A'])
                if not frame.is_integer() or frame < 0 or not cells.get('B'):
                    raise ValueError('Invalid frame/chord annotation')
                values.append((int(frame), cells['B']))
    if not values or values[0][0] != 0 or any(a[0] >= b[0] for a, b in zip(values, values[1:])):
        raise ValueError('Frame labels must begin at zero and increase strictly')
    return values


def source_video_rows(number):
    path = SOURCE / f'videos/video{number}.mov'
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        # MOV container frame counts overstate some files; count actual decoded frames.
        count = 0
        while cap.grab():
            count += 1
        cap.release(); cap = cv2.VideoCapture(str(path))
        labels = frame_labels(SOURCE / f'videos/video{number}_labels.xlsx')
        if not cap.isOpened() or not 0 < fps <= 240 or labels[-1][0] >= count:
            raise ValueError('Annotation extends beyond video or video metadata is invalid')
        targets = {}
        for hold, (start, chord) in enumerate(labels):
            end = labels[hold + 1][0] if hold + 1 < len(labels) else count
            lo, hi = start + 6, end - 6
            if hi <= lo:
                continue
            for frame in np.unique(np.linspace(lo, hi - 1, 4).round().astype(int)):
                targets[int(frame)] = (hold, chord)
        frame = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame in targets:
                hold, chord = targets.pop(frame)
                crop, _ = crop_roi(bgr, VIDEO_ROI)
                yield {'chord': chord if chord in LABELS else 'unknown', 'source_chord': chord,
                    'corpus': 'albert_video', 'instructor_id': f'video_player_{(number - 1) // 7 + 1}',
                    'group': f'video_{number}_hold_{hold}', 'hold_id': f'video_{number}_hold_{hold}',
                    'frame_id': f'video_{number}_frame_{frame}', 'video_number': number,
                    'frame': int(frame), 'seconds': float(frame / fps), 'decoded_video_frames': count, 'roi': list(VIDEO_ROI),
                    'split': 'train' if number < 15 else 'development'}, prepare_rgb(crop)
            frame += 1
        if targets:
            raise ValueError(f'Video {number} ended before intended annotated frames {sorted(targets)}')
    finally:
        cap.release()


def prepare():
    if (WORK / 'inputs.npz').exists():
        raise FileExistsError('Preserve the neural data preparation')
    receipt = json.loads((SOURCE / 'download_manifest.json').read_text())
    if any(sha256(SOURCE / r['path']) != r['sha256'] for r in receipt['files']):
        raise ValueError('Pinned source media or labels changed')
    rows, images = [], []
    for number in range(1, 22):
        if number == 7:
            continue  # Source 7 repeats source 13's decoded video with incompatible labels.
        for row, image in source_video_rows(number):
            rows.append(row); images.append(image)
    video_count = len(rows)
    # Keep the original four tutorial instructors and cleaned C/G/D public-training pool.
    data = Path('scratch/ta_feedback_20261108/chord_data')
    manifest = json.loads((data / 'manifest.json').read_text())
    ids = [i for i, r in enumerate(manifest) if r['split'] == 'train' and r['view'] == 0]
    with np.load(data / 'inputs.npz', allow_pickle=False) as z:
        old_images = z['images'][ids]
    for i, image in zip(ids, old_images):
        rows.append({**manifest[i], 'split': 'train'}); images.append(image)
    del old_images
    added = json.loads(Path('scratch/basic_chords_rgb_20261109/download_manifest.json').read_text())
    for i, row in enumerate(added):
        if sha256(row['path']) != row['sha256']:
            raise ValueError('Pinned added photo changed')
        bgr = cv2.imread(row['path'])
        if bgr is None:
            raise ValueError('Added photo could not be decoded')
        rows.append({**row, 'split': 'train', 'corpus': 'keck', 'instructor_id': 'keck_unresolved',
                     'group': 'keck_capture_' + row['chord'], 'hold_id': 'keck_capture_' + row['chord'], 'frame_id': f'keck_added_{i}'})
        images.append(prepare_rgb(bgr))
    # Existing source labels, deduplicated against all model-visible inputs below.
    for i, row in enumerate(json.loads(Path('data/image_manifest.json').read_text())):
        if row['split'] != 'train' or row['chord'] not in ('Em', 'Am'):
            continue
        if sha256(row['path']) != row['sha256']:
            raise ValueError('Pinned Em/Am image changed')
        bgr = cv2.imread(row['path'])
        if bgr is None:
            raise ValueError('Could not decode an Em/Am photo')
        group = Path(row['remote']).name.split('.rf.')[0]
        rows.append({**row, 'split': 'train', 'corpus': 'huggingface', 'instructor_id': 'hf_unresolved',
                     'group': group, 'hold_id': group, 'frame_id': f'hf_em_am_{i}'})
        images.append(prepare_rgb(bgr))
    tom = Path('scratch/supervised_sources/h-Riif23Q1M.mp4')
    expected = next(r['sha256'] for r in json.loads(Path('results/supervised_chords_v1/protocol.json').read_text())['sources'] if r.get('source_id') == 'h-Riif23Q1M')
    if sha256(tom) != expected:
        raise ValueError('Reviewed Em tutorial source changed')
    cap = cv2.VideoCapture(str(tom))
    try:
        for hold, (start, end) in enumerate(((86.5, 88.5), (91., 94.5))):
            for i, seconds in enumerate(np.linspace(start, end, 8)):
                cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000); ok, bgr = cap.read()
                if not ok:
                    raise ValueError('Em teaching interval could not be decoded')
                crop, _ = crop_roi(bgr, (.34, .43, .56, .81))
                rows.append({'chord': 'Em', 'split': 'train', 'corpus': 'tutorial', 'instructor_id': 'tom_godfrey',
                     'group': f'tom_Em_{hold}', 'hold_id': f'tom_Em_{hold}', 'frame_id': f'tom_Em_{hold}_{i}',
                     'seconds': float(seconds), 'label_evidence': 'On-screen selected Em diagram and spoken fingering demonstration; provisional AI shape review, no human contact verification'})
                images.append(prepare_rgb(crop))
    finally:
        cap.release()
    import hashlib
    blocked = {hashlib.sha256(im.tobytes()).hexdigest() for r, im in zip(rows, images) if r['split'] != 'train'}
    seen, keep, removed = {}, [], Counter()
    for i, (row, im) in enumerate(zip(rows, images)):
        digest = hashlib.sha256(im.tobytes()).hexdigest()
        if row['split'] == 'train' and digest in blocked:
            removed['development_overlap'] += 1; continue
        if row['split'] == 'train' and digest in seen:
            if seen[digest] != row['chord']:
                raise ValueError('Conflicting labels on identical training pixels')
            removed['same_label_duplicate'] += 1; continue
        if row['split'] == 'train':
            seen[digest] = row['chord']
        keep.append(i)
    WORK.mkdir(parents=True, exist_ok=True)
    kept = [rows[i] for i in keep]
    np.savez_compressed(WORK / 'inputs.npz', images=np.stack([images[i] for i in keep]))
    (WORK / 'rows.json').write_text(json.dumps(kept, indent=2) + '\n')
    audit = {'source_videos': 21, 'admitted_videos': 20, 'source_bytes': sum(r['bytes'] for r in receipt['files']),
         'video7_excluded': '717 decoded frames but labels extend to frame890; five checked decoded frames exactly equal source13. Source containers differ.',
         'video_sample_fields': video_count, 'transition_guard_frames': 6, 'video_roi': list(VIDEO_ROI),
         'counts': {s: dict(Counter(r['chord'] for r in kept if r['split'] == s)) for s in ('train', 'development')},
         'video_holds': {s: len({r['hold_id'] for r in kept if r['split'] == s and r['corpus'] == 'albert_video'}) for s in ('train', 'development')},
         'missing_development_chords': sorted(set(LABELS[:-1]) - {r['chord'] for r in kept if r['split'] == 'development'}),
         'removed': dict(removed), 'media_receipt_sha256': sha256(SOURCE / 'download_manifest.json'),
         'inputs_sha256': sha256(WORK / 'inputs.npz'), 'rows_sha256': sha256(WORK / 'rows.json'),
         'limits': 'Video player3 excluded from video training; public-photo person/near-duplicate overlap unresolved. Released boundaries are provisional; no Em in this video release. Supplementary Will Em check must remain separate. Not a broad blind-player evaluation.'}
    (WORK / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == '__main__':
    prepare()
