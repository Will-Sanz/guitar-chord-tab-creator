"""Frozen final geometry model versus RGB on the existing 143 development inputs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import finger_fret_chords as chords
import finger_fret_named as named
from supervised_model import ChordPredictor, sha256
from ta_chords_experiment import load_inputs

ROOT = Path(__file__).resolve().parent


def main():
    import torch
    output = ROOT / 'reused_predictions.json'
    if output.exists(): raise FileExistsError('Retain the first frozen reused-development scoring')
    selected = json.loads((ROOT / 'selection.json').read_text())
    if sha256(ROOT / 'pose.pt') != selected['pose_sha256'] or sha256(ROOT / 'geometry_chords.npz') != selected['head_sha256']:
        raise ValueError('Final selection changed')
    rows, images, audit = load_inputs('scratch/ta_feedback_20261108/chord_data', 'evaluation')
    assert len(rows) == len(images) == 143
    model = named.NamedPredictor(ROOT / 'pose.pt'); state, _ = chords.load(ROOT / 'geometry_chords.npz')
    reference = ChordPredictor('results/ta_feedback_2026_11_08/selected_rgb.pt'); torch.set_num_threads(4)
    ledger = []
    for row, rgb in zip(rows, images):
        p = model.predict_rgb(rgb); scale = max(rgb.shape[:2]) / 128
        x, ok = named.features(p['fingers'][:, :2]/scale, p['finger_valid'], p['frets'][:, :2]/scale,
                               p['strings'][:, :2]/scale, p['string_valid'])
        y, probability = chords.predict(x[None], [ok], state)
        label, _, rgb_probability = reference.predict_bgr(rgb[..., ::-1].copy())
        probability = probability[0] if ok else np.array([0., 0., 0., 1.])
        ledger.append({**{k: row[k] for k in ('frame_id', 'hold_id', 'instructor_id', 'chord', 'split')},
                       'geometry_available': bool(ok), 'prediction': chords.LABELS[y[0]], 'probabilities': probability.tolist(),
                       'rgb_prediction': label, 'rgb_probabilities': rgb_probability.tolist(),
                       'finger_markers': int(p['finger_valid'].sum()), 'string_markers': int(p['string_valid'].sum())})
    partitions = {}
    for split in sorted({r['split'] for r in ledger}):
        subset = [r for r in ledger if r['split'] == split]
        truth = [chords.LABELS.index(r['chord']) for r in subset]
        result = {'frames': len(subset), 'geometry_available': sum(r['geometry_available'] for r in subset),
                  'geometry_frame': chords.metrics(truth, [chords.LABELS.index(r['prediction']) for r in subset]),
                  'rgb_frame': chords.metrics(truth, [chords.LABELS.index(r['rgb_prediction']) for r in subset])}
        if split == 'external':
            holds = defaultdict(list)
            for row in subset: holds[row['hold_id']].append(row)
            htruth, predicted, rgb_predicted = [], [], []
            for values in holds.values():
                assert len({r['chord'] for r in values}) == 1
                htruth.append(chords.LABELS.index(values[0]['chord']))
                prob = np.mean([r['probabilities'] for r in values], axis=0)
                y = int(prob.argmax()); predicted.append(y if prob[y] >= float(state['threshold']) else 3)
                rgb_predicted.append(int(np.mean([r['rgb_probabilities'] for r in values], axis=0).argmax()))
            result.update(holds=len(holds), geometry_hold=chords.metrics(htruth, predicted), rgb_hold=chords.metrics(htruth, rgb_predicted))
        partitions[split] = result
    result = {'partitions': partitions, 'input_audit': audit,
              'pose_sha256': selected['pose_sha256'], 'head_sha256': selected['head_sha256'],
              'warning': 'All inputs are reused development material. Older RGB/source overlap is unresolved; no new blind person/live-camera claim.',
              'hold_rule': 'Average all four probabilities; missing geometry contributes unknown=1; use the frozen head threshold.'}
    output.write_text(json.dumps(ledger, indent=2) + '\n')
    (ROOT / 'reused_results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(ROOT))
    args = parser.parse_args(); ROOT = Path(args.output)
    main()
