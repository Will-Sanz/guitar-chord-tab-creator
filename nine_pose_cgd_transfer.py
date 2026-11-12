"""Transfer the documented C/G/D hybrid RBF settings without development retuning."""
import json
from pathlib import Path
import time
import numpy as np
from balanced_nine import score, selfcheck
from nine_chord_followup import LABELS
from nine_goal_train import data, WORK
from supervised_model import sha256
from ta_edge_experiment import fit, predict
from train_basic_chords import save

OUT = Path('results/nine_goal_2026_11_11/pose_cgd_transfer_2026_11_12')


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / 'declaration.json').exists(): raise FileExistsError('Preserve declared comparison')
    selfcheck()
    rows, images, validation, vimages = data(); del images, vimages
    rows += json.loads((WORK / 'licensed_expanded_rows.json').read_text())
    source = Path('results/nine_goal_2026_11_11/pose/selection.json')
    old = json.loads(source.read_text()); featurefile = WORK / 'pose_features.npz'
    assert sha256(featurefile) == old['feature_sha256']
    identity = sha256(WORK / 'licensed_expanded_inputs.npz') + sha256('scratch/ta_edges_20261111/inputs.npz') + sha256('scratch/balanced_nine_20261111/inputs.npz')
    with np.load(featurefile, allow_pickle=False) as z:
        assert str(z['identity']) == identity
        features, available = z['features'], z['available']
    assert len(rows) == 2914 and features.shape == (3049, 441) and len(validation) == 135
    assert np.isfinite(features).all() and available.shape == (3049,)
    save(OUT / 'declaration.json', {'date': '2026-11-12', 'primary': 'known9_gamma0.25',
        'basis': 'Documented successful hybrid rbf3 gamma.25, regularization1; transfer its known-chord-only head to nine targets',
        'features': 'Same441D 2D/3D joint relationships and world-availability flag', 'regularization': 1.,
        'variants': ['known9_gamma0.25', 'known9_gamma1.0', 'with_unknown10_gamma0.25'],
        'selection': 'Primary fixed before scoring; controls do not replace it retrospectively',
        'development': 'Same exposed27holds/135frames,3holds/chord; missing detections count unknown; cutoff.4 unchanged',
        'code_sha256': sha256(__file__), 'kernel_code_sha256': sha256('ta_edge_experiment.py'),
        'cache_sha256': sha256(featurefile), 'parent_selection_sha256': sha256(source), 'final_test_opened': False})
    started = time.monotonic(); results = {}
    for name, labels, gamma in [('known9_gamma0.25', LABELS[:-1], .25), ('known9_gamma1.0', LABELS[:-1], 1.), ('with_unknown10_gamma0.25', LABELS, .25)]:
        ids = [i for i, row in enumerate(rows) if available[i] and row['chord'] in labels]
        state = fit(features[ids], [rows[i] for i in ids], labels, 1., gamma)
        p = predict(features[len(rows):], state)
        if len(labels) == 9: p = np.c_[p, np.zeros(len(p))]
        p[~available[len(rows):]] = np.eye(10)[9]
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-8)
        metrics, ledger = score(validation, p)
        raw_correct = sum(LABELS[int(np.argmax(r['probabilities']))] == r['truth'] for r in ledger['holds'])
        results[name] = {'metrics': metrics, 'argmax_without_cutoff_correct': raw_correct, 'training_fields': len(ids)}
        np.savez_compressed(OUT / (name + '.npz'), **state)
        save(OUT / (name + '_predictions.json'), ledger)
        print(name, metrics['holds']['correct'], '/27; rawargmax', raw_correct, flush=True)
    save(OUT / 'results.json', {'variants': results, 'seconds': time.monotonic() - started, 'final_test_opened': False,
        'model_hashes': {p.name: sha256(p) for p in OUT.glob('*.npz')}})


if __name__ == '__main__': main()
