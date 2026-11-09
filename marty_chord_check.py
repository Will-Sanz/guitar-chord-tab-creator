"""Prepare and score a new eight-chord teaching source without training on it."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import eight_chord_neural as neural
from eight_chord_centered import ROOT, center_rgb, Predictor
from predict import crop_roi
from score_eight_chord_model import frame_records, hold_records, summarize
from supervised_model import prepare_rgb, sha256
from train_basic_chords import save

WORK = Path('scratch/marty_chord_check_20261109')
SOURCE = Path('scratch/eight_chord_tutorials_20261109')
HOLDS = {'G': (700, 710), 'C': (760.3, 760.5), 'D': (424, 424.5), 'A': (362, 365),
         'E': (866, 869), 'Em': (200, 201), 'Am': (805, 806), 'Dm': (138.6, 138.8)}
ROI = (.65, .30, .95, .84)
DURATION = .2


def prepare():
    if WORK.exists():
        raise FileExistsError('Preserve new-source preparation')
    sources = {}; images, rows = [], []
    for chord, starts in HOLDS.items():
        video_id = 'GlN76a1_Hig' if chord == 'Dm' else 'NiGl4qFTIiw'
        path = SOURCE / ('marty_' + video_id + '.mp4')
        sources[video_id] = {'url': 'https://www.youtube.com/watch?v=' + video_id,
             'video_sha256': sha256(path), 'captions_sha256': sha256(SOURCE / ('marty_' + video_id + '.en.vtt'))}
        cap = cv2.VideoCapture(str(path))
        try:
            for hold, start in enumerate(starts):
                for fraction in (1/3, 2/3):
                    seconds = start + DURATION * fraction; cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000); ok, frame = cap.read()
                    if not ok:
                        raise ValueError('Intended new-source sample is not decodable')
                    crop, _ = crop_roi(frame, ROI); image = prepare_rgb(crop); images.append(image)
                    rows.append({'chord': chord, 'seconds': seconds, 'video_id': video_id, 'roi': list(ROI),
                         'hold_id': f'marty_{chord}_{hold}', 'input_sha256': hashlib.sha256(image.tobytes()).hexdigest()})
        finally:
            cap.release()
    assert len(rows) == 32 and len({r['hold_id'] for r in rows}) == 16
    WORK.mkdir(); np.savez_compressed(WORK / 'inputs.npz', images=np.stack(images)); save(WORK / 'rows.json', rows)
    save(ROOT / 'marty_inputs.json', {'sources': sources, 'windows': HOLDS, 'window_seconds': DURATION, 'roi': list(ROI),
         'inputs_sha256': sha256(WORK / 'inputs.npz'), 'rows_sha256': sha256(WORK / 'rows.json'),
         'protocol_sha256': sha256(ROOT / 'MARTY_PROTOCOL.md'), 'prepared_without_chord_inference': True,
         'frames': 32, 'windows': 16, 'instructors': 1, 'labels': 'Provisional explicit teaching and AI visual review, no human verification'})
    print('New Marty source:32frames/16windows prepared without classifier inference.', flush=True)


def score():
    import torch
    torch.set_num_threads(4)
    if (ROOT / 'marty_results.json').exists():
        raise FileExistsError('Preserve first new-source scores')
    receipt = json.loads((ROOT / 'marty_inputs.json').read_text())
    if sha256(WORK / 'inputs.npz') != receipt['inputs_sha256'] or sha256(WORK / 'rows.json') != receipt['rows_sha256']:
        raise ValueError('New-source inputs changed')
    paths = {'model7_control': Path('results/eight_chord_teachers_2026_11_09/finetuned.pt'), 'model8_primary': ROOT / 'finetuned.pt'}
    frozen = {name: sha256(path) for name, path in paths.items()}
    for name, path in paths.items():
        assert frozen[name] == json.loads((path.parent / 'artifacts.json').read_text())['checkpoints'][path.name]
    save(ROOT / 'marty_freeze.json', {'models': frozen, 'input_receipt_sha256': sha256(ROOT / 'marty_inputs.json'),
         'both_models_frozen_before_first_new_source_chord_inference': True})
    rows = json.loads((WORK / 'rows.json').read_text())
    with np.load(WORK / 'inputs.npz', allow_pickle=False) as z:
        images = z['images']
    results, ledgers = {}, {}
    for name, path in paths.items():
        if name == 'model7_control':
            model, _ = neural.load_checkpoint(path); p = neural.probabilities(model, images)
        else:
            predictor = Predictor(path); centered, available = [], []
            for image in images:
                value, ok, _ = center_rgb(image, predictor.detector); centered.append(value); available.append(ok)
            p = neural.probabilities(predictor.model, np.stack(centered)); p[~np.array(available)] = np.eye(9)[-1]
        frame = frame_records(rows, p); holds = hold_records(rows, p)
        score = summarize(holds); passed = score['correct'] >= 12 and all(score['per_class'][c]['correct'] >= 1 for c in neural.LABELS[:-1])
        results[name] = {'model_sha256': frozen[name], 'frames': summarize(frame), 'windows': score, 'pilot_target_passed': passed}
        ledgers[name] = {'frames': frame, 'windows': holds}
        print(name, {c: f'{v["correct"]}/{v["total"]}' for c, v in score['per_class'].items() if v['total']}, 'pilot target', passed, flush=True)
    save(ROOT / 'marty_results.json', results); save(ROOT / 'marty_predictions.json', ledgers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('command', choices=('prepare', 'score'))
    args = parser.parse_args(); {'prepare': prepare, 'score': score}[args.command]()
