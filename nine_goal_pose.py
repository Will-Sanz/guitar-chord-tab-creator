"""Cheap nine-chord 2D/3D pose comparison on the same development split."""
import json
from pathlib import Path
import time
import cv2
import numpy as np
from balanced_nine import score, selfcheck
from joint_graph_experiment import assets_check
from joint_world_experiment import Encoder
from nine_chord_followup import LABELS
from nine_goal_train import data, WORK
from supervised_model import sha256
from ta_edge_experiment import fit, predict
from train_basic_chords import save

OUT = Path('results/nine_goal_2026_11_11/pose')


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / 'selection.json').exists(): raise FileExistsError('Preserve first pose selection')
    selfcheck(); cv2.setNumThreads(2); assets_check()
    rows, images, validation, vimages = data()
    freeze = json.loads((OUT.parent / 'licensed_expanded_input_freeze.json').read_text())
    review = json.loads((OUT.parent / 'licensed_expanded_input_review.json').read_text())
    cache = WORK / 'licensed_expanded_inputs.npz'; rowfile = WORK / 'licensed_expanded_rows.json'
    assert review['admitted'] and review['input_sha256'] == freeze['inputs_sha256'] == sha256(cache)
    assert sha256(rowfile) == freeze['rows_sha256']
    extra = json.loads(rowfile.read_text()); rows += extra
    with np.load(cache, allow_pickle=False) as z: images = np.concatenate([images, z['images']])
    started = time.monotonic(); featurefile = WORK / 'pose_features.npz'
    identity = sha256(cache) + sha256('scratch/ta_edges_20261111/inputs.npz') + sha256('scratch/balanced_nine_20261111/inputs.npz')
    if not featurefile.exists():
        encoder = Encoder(); fields = np.concatenate([images, vimages]); features, available = [], []
        for i, im in enumerate(fields):
            x, ok = encoder.features(im); features.append(x); available.append(ok)
            if i % 500 == 0: print('pose fields', i, '/', len(fields), flush=True)
        np.savez_compressed(featurefile, features=np.stack(features), available=np.array(available), identity=np.array(identity))
    with np.load(featurefile, allow_pickle=False) as z:
        assert str(z['identity']) == identity
        features, available = z['features'], z['available']
    assert features.shape == (len(images) + len(vimages), 441) and np.isfinite(features).all()
    results = {}; best = (-1, '')
    for name, columns in [('2d', slice(0, 220)), ('3d', slice(220, 440)), ('hybrid', slice(0, 441))]:
        good = available.copy()
        if name == '3d': good &= features[:, -1] == 1
        ids = np.flatnonzero(good[:len(images)]); train = [rows[i] for i in ids]
        assert set(r['chord'] for r in train) == set(LABELS)
        for ridge in (.1, 1., 10.):
            state = fit(features[ids, columns], train, LABELS, ridge)
            p = predict(features[len(images):, columns], state)
            p[~good[len(images):]] = np.eye(10)[9]
            metric, ledger = score(validation, p); key = f'{name}_ridge{ridge}'
            results[key] = {'metrics': metric, 'training_available': len(ids), 'validation_available': int(good[len(images):].sum())}
            value = metric['holds']['balanced_accuracy']
            if value > best[0]:
                best = (value, key); np.savez_compressed(OUT / 'selected.npz', **state, descriptor=np.array(name))
                save(OUT / 'selected_validation.json', {'variant': key, 'metrics': metric, 'predictions': ledger})
            print(key, metric['holds']['correct'], '/27', flush=True)
    save(OUT / 'selection.json', {'selected': best[1], 'variants': results, 'code_sha256': sha256(__file__),
        'feature_sha256': sha256(featurefile), 'selected_sha256': sha256(OUT / 'selected.npz'),
        'seconds': time.monotonic() - started, 'validation_only': True, 'final_test_opened': False,
        'limits': 'Predicted joints, unverified physical contacts; missing hand outputs count as unknown failures.'})


if __name__ == '__main__': main()
