"""Scale small chord heads through pairwise RBF decisions and a C/G/D safeguard."""
import itertools
import json
from pathlib import Path
import time
import numpy as np
from balanced_nine import inputs, score, selfcheck
from joint_graph_experiment import weights
from nine_chord_followup import LABELS
from nine_goal_train import data
from nine_joint_specialists import ROOT, WORK, PARENT, CGD, cgd_probabilities, hold_guard
from supervised_model import sha256
from ta_edge_experiment import fit, predict
from train_basic_chords import save

OUT = ROOT / 'pair_specialists_2026_11_12'
PAIRS = list(itertools.combinations(range(9), 2))


def couple(pair):
    if pair.ndim != 3 or pair.shape[1:] != (9, 9) or not np.isfinite(pair).all(): raise ValueError('Expected finite pair probabilities')
    q = pair.clip(1e-5, 1-1e-5)
    return np.log(q / (1-q)).sum(2) / 9


def probabilities(logits, temperature):
    z = logits / temperature; z -= z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)


def safeguard(p, pair, base, available, threshold):
    if threshold > 1: result = base.copy()
    else:
        top = p.argmax(1); old = base.argmax(1).clip(0, 8)
        use = ((top >= 3) & (pair[np.arange(len(top)), top, old] >= threshold) & (p.max(1) >= .4)) | (base.max(1) < .4)
        result = base.copy(); result[use, :9] = p[use]; result[use, 9] = 0
    result[~available] = np.eye(10)[9]
    return result


def pair_predictions(x, rows, ti, query, base_query, size, gamma, save_states=False):
    matrix = np.full((len(query), 9, 9), .5)
    for a, b in PAIRS:
        if b < 3:
            total = base_query[:, a] + base_query[:, b]
            q = np.divide(base_query[:, a], total, out=np.full(len(query), .5), where=total > 0)
        else:
            labels = (LABELS[a], LABELS[b]); ids = [i for i in ti if rows[i]['chord'] in labels]
            state = fit(x[ids, :size], [rows[i] for i in ids], labels, 1., gamma)
            q = predict(query[:, :size], state)[:, 0]
            if save_states: np.savez_compressed(OUT / f'pair_{a}_{b}.npz', **state)
        matrix[:, a, b] = q; matrix[:, b, a] = 1-q
    return matrix


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / 'declaration.json').exists(): raise FileExistsError('Preserve paired specialist comparison')
    selfcheck(); original_rows, image, validation, vi = data(); del image, vi
    source = json.loads((ROOT / 'pose/selection.json').read_text()); assert sha256(PARENT / 'pose_features.npz') == source['feature_sha256']
    extra = json.loads((WORK / 'rows.json').read_text()); audit = json.loads((ROOT / 'specialists_2026_11_12/inputs.json').read_text())
    assert sha256(WORK / 'features.npz') == audit['feature_sha256'] and sha256(WORK / 'rows.json') == audit['rows_sha256']
    keep = [i for i, r in enumerate(original_rows) if r['chord'] != 'unknown']; rows = [original_rows[i] for i in keep] + extra
    with np.load(PARENT / 'pose_features.npz', allow_pickle=False) as z: old_x, old_ok = z['features'][:2654][keep], z['available'][:2654][keep]
    with np.load(WORK / 'features.npz', allow_pickle=False) as z: x = np.concatenate([old_x, z['train']]); available = np.r_[old_ok, z['available']]; vx, vok = z['development'], z['development_available']
    assert len(rows) == len(x) == 2991
    cv_ids = np.arange(len(old_x), len(x)); people = sorted({r['instructor_id'] for r in extra}); person = np.array([r['instructor_id'] for r in rows])
    assert not set(person[:len(old_x)]) & set(people)
    base = cgd_probabilities(x, available); base_holds = score(extra, base[cv_ids])[1]['holds']; cvw = weights(extra); cvw /= cvw.sum()
    configs = list(itertools.product((220, 441), (.25, 1.))); thresholds = (.55, .7, .85, .95, 1.01); temperatures = (.1, .25, .5, 1., 2.)
    save(OUT / 'declaration.json', {'configs': configs, 'ridge': 1., 'thresholds': thresholds, 'temperatures': temperatures,
        'coupling': 'Complete-graph least-squares log odds: sum_j logit(p_i_given_i_or_j)/9, then softmax',
        'temperature_selection': 'Minimum class/source/hold-weighted OOF log loss; never development accuracy',
        'model_selection': 'Preserve every OOF correct C/G/D hold, then nine-class balanced accuracy; prefer higher safeguard threshold',
        'training_fields': len(rows), 'oof_fields': 477, 'oof_holds': 48, 'held_creators': people,
        'folds': 'Exclude all known rows of held creator; legacy photos remain training background, as in original C/G/D procedure',
        'limits': 'Unresolved person identities in legacy photos preclude a global person-independence claim; CV is known-source held-out, not fresh final',
        'code_sha256': sha256(__file__), 'kernel_sha256': sha256('ta_edge_experiment.py'), 'source_cache_sha256': source['feature_sha256'],
        'licensed_cache_sha256': audit['feature_sha256'], 'frozen_cgd_sha256': sha256(CGD), 'final_test_opened': False, 'paid_compute': False})
    started = time.monotonic(); candidates = []; best = None; truth = np.array([LABELS.index(r['chord']) for r in extra])
    for size, gamma in configs:
        pairs = np.full((477, 9, 9), .5)
        for held in people:
            ti = np.flatnonzero((person != held) & available); local = np.flatnonzero(person[cv_ids] == held); ids = cv_ids[local]
            assert not set(person[ti]) & set(person[ids])
            pairs[local] = pair_predictions(x, rows, ti, x[ids], base[ids], size, gamma)
        logits = couple(pairs)
        losses = [float(np.sum(cvw * -np.log(probabilities(logits, t)[np.arange(477), truth].clip(1e-8)))) for t in temperatures]
        temperature = temperatures[int(np.argmin(losses))]; p = probabilities(logits, temperature)
        for threshold in thresholds:
            final = safeguard(p, pairs, base[cv_ids], available[cv_ids], threshold); metrics, ledger = score(extra, final); guard = hold_guard(base_holds, ledger['holds'])
            candidate = {'size': size, 'gamma': gamma, 'temperature': temperature, 'temperature_log_losses': losses, 'threshold': threshold,
                'correct': metrics['holds']['correct'], 'balanced_accuracy': metrics['holds']['balanced_accuracy'], 'preserves_cgd': guard}
            candidates.append(candidate); key = (guard, metrics['holds']['balanced_accuracy'], threshold, -gamma)
            if best is None or key > best[0]: best = (key, candidate, ledger, metrics)
        print('Pairwise', size, gamma, 'bestCV', best[1]['correct'], '/48;guard', best[1]['preserves_cgd'], flush=True)
    selected = best[1]; ti = np.flatnonzero(available)
    pairs = pair_predictions(x, rows, ti, vx, cgd_probabilities(vx, vok), selected['size'], selected['gamma'], True)
    p = probabilities(couple(pairs), selected['temperature']); final = safeguard(p, pairs, cgd_probabilities(vx, vok), vok, selected['threshold'])
    metrics, ledger = score(validation, final); save(OUT / 'cv_predictions.json', best[2]); save(OUT / 'development_predictions.json', ledger)
    save(OUT / 'selection.json', {'candidates': candidates, 'selected': selected, 'cv': best[3], 'development': metrics,
        'seconds': time.monotonic()-started, 'model_hashes': {p.name: sha256(p) for p in OUT.glob('*.npz')}, 'final_test_opened': False, 'website_changed': False})
    print('Frozen paired selection', metrics['holds']['correct'], '/27', flush=True)


if __name__ == '__main__': main()
