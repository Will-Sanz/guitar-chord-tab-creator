"""Recompute saved development predictions from safely reloaded local model arrays."""
import json
from pathlib import Path
import numpy as np
from balanced_nine import score
from nine_joint_specialists import ROOT, WORK, feature_columns, cgd_probabilities, route
from nine_pair_specialists import PAIRS, couple, probabilities, safeguard
from supervised_model import sha256
from ta_edge_experiment import predict
from train_basic_chords import save


def load(path, expected):
    assert sha256(path) == expected
    with np.load(path, allow_pickle=False) as z: return {k: z[k] for k in z.files}


def compare(directory, filename, p, rows, expected):
    ledger = json.loads((directory / filename).read_text())
    ref = np.array([r['probabilities'] for r in ledger['frames']])
    assert p.shape == ref.shape == (135, 10) and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    np.testing.assert_allclose(p, ref, atol=1e-10, rtol=1e-10)
    metrics, _ = score(rows, p); assert metrics['holds']['correct'] == expected
    return {'correct': expected, 'holds': 27, 'recomputed_frames': 135, 'max_probability_error': float(np.abs(p-ref).max())}


def main():
    rows = json.loads(Path('scratch/balanced_nine_20261111/rows.json').read_text())
    for name, cache in [('specialists_2026_11_12', 'features.npz'), ('specialists_board_2026_11_12', 'board_features.npz'),
            ('specialists_neck_2026_11_12', 'neck_features.npz'), ('specialists_native_2026_11_12', 'native_features.npz')]:
        directory = ROOT / name; selection = json.loads((directory / 'selection.json').read_text()); audit = json.loads((directory / 'inputs.json').read_text())
        assert sha256(WORK / cache) == audit['feature_sha256']
        with np.load(WORK / cache, allow_pickle=False) as z: x, available = z['development'], z['development_available']
        model = lambda key: load(directory / key, selection['model_hashes'][key])
        router, other, direct = model('router.npz'), model('remaining.npz'), model('direct.npz')
        assert tuple(router['labels']) == ('cgd', 'other') and tuple(other['labels']) == ('A', 'E', 'Em', 'Am', 'Dm', 'F')
        columns = feature_columns(selection['routed']['descriptor'])
        p = route(cgd_probabilities(x, available), predict(x[:, columns], other), predict(x[:, columns], router), available, selection['routed']['threshold'])
        routed = compare(directory, 'development_predictions.json', p, rows, selection['routed_development']['holds']['correct'])
        columns = feature_columns(selection['direct_config'][0]); p = np.c_[predict(x[:, columns], direct), np.zeros(len(x))]; p[~available] = np.eye(10)[9]
        control = compare(directory, 'direct_development_predictions.json', p, rows, selection['direct_development']['holds']['correct'])
        save(directory / 'verification.json', {'routed': routed, 'direct': control, 'model_hashes_checked': True, 'safe_array_loading': True})
        save(directory / 'decision.json', {'promote': False, 'reason': 'Fails nine-chord improvement/90% gate; current website control15/27 and best development candidate17/27.',
            'routed_correct': routed['correct'], 'direct_correct': control['correct'], 'total': 27,
            'cv_cgd_guard_passed': selection['routed']['preserves_cgd'], 'final_test_opened': False, 'website_changed': False})
        print(name, routed['correct'], control['correct'], 'verified', flush=True)
    directory = ROOT / 'pair_specialists_2026_11_12'; selection = json.loads((directory / 'selection.json').read_text()); selected = selection['selected']
    with np.load(WORK / 'features.npz', allow_pickle=False) as z: x, available = z['development'], z['development_available']
    base = cgd_probabilities(x, available); pairs = np.full((len(x), 9, 9), .5)
    for a, b in PAIRS:
        if b < 3:
            total = base[:, a] + base[:, b]; q = np.divide(base[:, a], total, out=np.full(len(x), .5), where=total > 0)
        else:
            name = f'pair_{a}_{b}.npz'; state = load(directory / name, selection['model_hashes'][name]); q = predict(x[:, :selected['size']], state)[:, 0]
        pairs[:, a, b] = q; pairs[:, b, a] = 1-q
    p = safeguard(probabilities(couple(pairs), selected['temperature']), pairs, base, available, selected['threshold'])
    result = compare(directory, 'development_predictions.json', p, rows, selection['development']['holds']['correct'])
    save(directory / 'verification.json', {**result, 'model_hashes_checked': True, 'safe_array_loading': True})
    save(directory / 'decision.json', {'promote': False, 'reason': 'Does not beat website15/27 or retained17/27 candidate; no fresh final justified.', 'correct': result['correct'], 'total': 27, 'final_test_opened': False, 'website_changed': False})
    print('pair_specialists', result['correct'], 'verified', flush=True)

    from benchmark_released_chord_cnn import Model, original_inputs, remap, RESEARCH, WEIGHTS_SHA
    from supervised_model import normalized
    import torch
    directory = ROOT / 'released_cnn_2026_11_12'
    report = json.loads((directory / 'results.json').read_text())
    assert sha256(directory / 'outputs.npz') == report['output_sha256']
    with np.load(directory / 'outputs.npz', allow_pickle=False) as z: raw, mapping = z['raw'], z['mapping']
    result = compare(directory, 'development_predictions.json', remap(raw[477:], mapping), rows, 4)
    checkpoint = RESEARCH / 'best_chord_cnn.pth'; assert sha256(checkpoint) == WEIGHTS_SHA
    model = Model().eval(); model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    calibration_rows = json.loads((WORK / 'rows.json').read_text())
    with np.load(WORK / 'images.npz', allow_pickle=False) as z: expected = z['train'][:8]
    images = original_inputs(calibration_rows[:8], expected)
    torch.set_num_threads(2)
    with torch.inference_mode(): cpu = torch.softmax(model(torch.from_numpy(normalized(images))), 1).numpy()
    np.testing.assert_allclose(cpu, raw[:8], atol=1e-4, rtol=1e-4)
    save(directory / 'verification.json', {**result, 'safe_checkpoint_reload': True, 'cpu_mps_frames': 8,
        'cpu_mps_max_probability_error': float(np.abs(cpu-raw[:8]).max()), 'checkpoint_hash_checked': True})
    save(directory / 'decision.json', {'promote': False, 'correct': 4, 'total': 27,
        'reason': 'Does not improve website. Missing publisher label map and unknown pretraining identities also limit interpretation.',
        'final_test_opened': False, 'website_changed': False})
    print('released_cnn', result['correct'], 'verified', flush=True)


if __name__ == '__main__': main()
