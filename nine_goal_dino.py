"""Frozen DINOv2 comparison, retaining coarse spatial finger/neck information."""
import json
import argparse
from pathlib import Path
import time
import numpy as np
import torch
from balanced_nine import score, selfcheck
from nine_goal_train import data, WORK
from nine_chord_followup import LABELS
from supervised_model import normalized, sha256
from ta_edge_experiment import fit, predict
from train_basic_chords import save
from transformer_chords import load_encoder, ASSETS, WEIGHTS_SHA

OUT = Path('results/nine_goal_2026_11_11/dino')


def main(aligned=False):
    global OUT
    if aligned: OUT = OUT.parent / 'dino_aligned'
    OUT.mkdir(exist_ok=True)
    if (OUT / 'selection.json').exists(): raise FileExistsError('Preserve first frozen-feature comparison')
    selfcheck(); rows, images, validation, vimages = data()
    cache, rowfile = WORK / 'licensed_expanded_inputs.npz', WORK / 'licensed_expanded_rows.json'
    freeze = json.loads((OUT.parent / 'licensed_expanded_input_freeze.json').read_text())
    review = json.loads((OUT.parent / 'licensed_expanded_input_review.json').read_text())
    assert review['admitted'] and review['input_sha256'] == freeze['inputs_sha256'] == sha256(cache)
    assert sha256(rowfile) == freeze['rows_sha256']
    rows += json.loads(rowfile.read_text())
    with np.load(cache, allow_pickle=False) as z: images = np.concatenate([images, z['images']])
    identity = sha256(cache) + sha256('scratch/ta_edges_20261111/inputs.npz') + sha256('scratch/balanced_nine_20261111/inputs.npz')
    if aligned:
        aligned_path = WORK / 'aligned_inputs.npz'
        audit = json.loads((OUT.parent / 'alignment.json').read_text())
        assert sha256(aligned_path) == audit['cache_sha256']
        with np.load(aligned_path, allow_pickle=False) as z:
            assert str(z['identity']) == identity and int(z['training_fields']) == len(images)
            fields = z['images']; images, vimages = fields[:len(images)], fields[len(images):]
        identity += sha256(aligned_path)
    save(OUT / 'declaration.json', {'encoder_sha256': WEIGHTS_SHA, 'code_sha256': sha256(__file__), 'input_identity': identity,
        'features': ['cls', 'cls_patch_mean', 'cls_spatial2x2'], 'ridge_candidates': [.1, 1., 10.],
        'selection': 'maximum 27-hold development balanced accuracy; deterministic first tie', 'final_test_opened': False})
    started = time.monotonic(); featurefile = WORK / ('dino_aligned_features.npz' if aligned else 'dino_features.npz')
    if not featurefile.exists():
        model = load_encoder(ASSETS); fields = np.concatenate([images, vimages]); features = []
        with torch.inference_mode():
            for start in range(0, len(fields), 8):
                output = model.forward_features(torch.from_numpy(normalized(fields[start:start+8])))
                patches = output['x_norm_patchtokens'].reshape(-1, 16, 16, 384).permute(0, 3, 1, 2)
                pooled = torch.nn.functional.adaptive_avg_pool2d(patches, (2, 2)).flatten(1)
                features.append(torch.cat([output['x_norm_clstoken'], pooled], 1).numpy())
                if start % 512 == 0: print('DINO fields', start, '/', len(fields), flush=True)
        np.savez_compressed(featurefile, features=np.concatenate(features), identity=np.array(identity))
    with np.load(featurefile, allow_pickle=False) as z:
        assert str(z['identity']) == identity; features = z['features']
    assert features.shape == (len(images) + len(vimages), 1920) and np.isfinite(features).all()
    means = features[:, 384:].reshape(-1, 384, 4).mean(2)
    variants = {'cls': features[:, :384], 'cls_patch_mean': np.c_[features[:, :384], means], 'cls_spatial2x2': features}
    results = {}; best = (-1., '')
    for name, x in variants.items():
        for ridge in (.1, 1., 10.):
            state = fit(x[:len(images)], rows, LABELS, ridge); p = predict(x[len(images):], state)
            metric, ledger = score(validation, p); key = f'{name}_ridge{ridge}'
            results[key] = metric
            if metric['holds']['balanced_accuracy'] > best[0]:
                best = (metric['holds']['balanced_accuracy'], key)
                np.savez_compressed(OUT / 'selected.npz', **state, descriptor=np.array(name))
                save(OUT / 'selected_validation.json', {'variant': key, 'metrics': metric, 'predictions': ledger})
            print(key, metric['holds']['correct'], '/27', flush=True)
    save(OUT / 'selection.json', {'selected': best[1], 'variants': results, 'feature_sha256': sha256(featurefile),
        'selected_sha256': sha256(OUT / 'selected.npz'), 'seconds': time.monotonic() - started, 'validation_only': True, 'final_test_opened': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--aligned', action='store_true')
    main(parser.parse_args().aligned)
