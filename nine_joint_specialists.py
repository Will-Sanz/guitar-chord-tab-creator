"""Small joint-based specialists selected on whole teaching performers, not test frames."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import time
import cv2
import numpy as np
from balanced_nine import inputs, score, selfcheck
from joint_graph_experiment import assets_check
from joint_world_experiment import Encoder
from nine_chord_followup import LABELS
from predict import crop_roi
from supervised_model import prepare_rgb, sha256
from ta_edge_experiment import fit, predict
from train_basic_chords import save

ROOT = Path('results/nine_goal_2026_11_11')
OUT = ROOT / 'specialists_2026_11_12'
WORK = Path('scratch/nine_specialists_20261112')
PARENT = Path('scratch/nine_goal_20261111')
CGD = Path('results/joint_hybrid_2026_11_09/rbf3.npz')


def route(cgd, other, gate, available, threshold):
    if cgd.shape != (len(gate), 10) or other.shape != (len(gate), 6) or gate.shape != (len(cgd), 2):
        raise ValueError('Unexpected specialist probability shapes')
    if not all(np.isfinite(x).all() for x in (cgd, other, gate)) or not 0 <= threshold <= 1:
        raise ValueError('Invalid routing values')
    remaining = np.zeros_like(cgd); remaining[:, 3:9] = other
    p = np.where((gate[:, 0] >= threshold)[:, None], cgd, remaining)
    p[~np.asarray(available, bool)] = np.eye(10)[9]
    return p


def cgd_probabilities(x, available):
    receipt = json.loads(Path('results/joint_hybrid_2026_11_09/selection.json').read_text())['variants']['rbf3']
    assert sha256(CGD) == receipt['model_sha256']
    with np.load(CGD, allow_pickle=False) as z: state = {k: z[k] for k in z.files}
    p = np.zeros((len(x), 10)); p[:, [1, 0, 2]] = predict(x[:, :441], state)
    p[~available] = np.eye(10)[9]
    return p


def prepare():
    OUT.mkdir(exist_ok=True); WORK.mkdir(exist_ok=True)
    if (OUT / 'inputs.json').exists(): raise FileExistsError('Preserve specialist input preparation')
    source = json.loads((ROOT / 'pose/selection.json').read_text()); cache = PARENT / 'pose_features.npz'
    assert sha256(cache) == source['feature_sha256']
    receipt = json.loads((ROOT / 'licensed_expanded_input_freeze.json').read_text())
    review = json.loads((ROOT / 'licensed_expanded_input_review.json').read_text())
    teacher_cache = PARENT / 'licensed_expanded_inputs.npz'; rowfile = PARENT / 'licensed_expanded_rows.json'
    assert review['admitted'] and review['input_sha256'] == receipt['inputs_sha256'] == sha256(teacher_cache)
    assert receipt['rows_sha256'] == sha256(rowfile)
    rows = json.loads(rowfile.read_text()); keep = [i for i, r in enumerate(rows) if r['corpus'] != 'ybF']
    with np.load(teacher_cache, allow_pickle=False) as z: images = list(z['images'][keep])
    with np.load(cache, allow_pickle=False) as z:
        x = list(z['features'][2914-260:2914][keep]); ok = list(z['available'][2914-260:2914][keep])
        vx, vok = z['features'][2914:].copy(), z['available'][2914:].copy()
    rows = [rows[i] for i in keep]; files = [cache, teacher_cache, rowfile]
    for prefix, inputkey, admitted in [('yb', 'cache_sha256', 'admitted'), ('andy_F', 'inputs_sha256', 'admitted'), ('minor_F', 'input_sha256', 'admitted_for_training')]:
        receiptfile, reviewfile = ROOT / (prefix + '_input_freeze.json' if prefix == 'yb' else prefix + '_freeze.json'), ROOT / (prefix + '_input_review.json' if prefix == 'yb' else prefix + '_review.json')
        receipt = json.loads(receiptfile.read_text()); review = json.loads(reviewfile.read_text())
        cachefile, rowfile = PARENT / (prefix + '_inputs.npz'), PARENT / (prefix + '_rows.json')
        assert review[admitted] and receipt[inputkey] == sha256(cachefile) and receipt['rows_sha256'] == sha256(rowfile)
        extra = json.loads(rowfile.read_text()); ids = review.get('admitted_indices', list(range(len(extra))))
        assert len(ids) == len(set(ids)) and all(0 <= i < len(extra) for i in ids)
        if prefix == 'andy_F':
            video = PARENT / 'andyF.mp4'; assert sha256(video) == receipt['source']['video_sha256']
            cap = cv2.VideoCapture(str(video)); raw = []
            try:
                for r in extra:
                    cap.set(cv2.CAP_PROP_POS_MSEC, r['seconds'] * 1000); success, bgr = cap.read()
                    if not success: raise ValueError('Failed Andy F decode')
                    raw.append(prepare_rgb(crop_roi(bgr, r['roi'])[0]))
            finally: cap.release()
        else:
            with np.load(cachefile, allow_pickle=False) as z: raw = z['raw']
        rows += [extra[i] for i in ids]; images += [raw[i] for i in ids]
        files += [cachefile, rowfile, receiptfile, reviewfile]
    assert len(rows) == len(images) == 477 and len(x) == 250 and vx.shape == (135, 441)
    assets_check(); cv2.setNumThreads(2); encoder = Encoder()
    for image in images[250:]:
        value, available = encoder.features(image); x.append(value); ok.append(available)
    x = np.stack(x); ok = np.array(ok, bool)
    for r in rows: r.update(benchmark='training_cv', hold_id=r.get('hold_id', r['group']))
    validation, vimages = inputs()
    import hashlib
    digest = lambda fields: {hashlib.sha256(im.tobytes()).hexdigest() for im in fields}
    assert not digest(images) & digest(vimages)
    assert len({r['instructor_id'] for r in rows}) == 6 and len({r['hold_id'] for r in rows}) == 48
    assert set(r['chord'] for r in rows) == set(LABELS[:-1]) and np.isfinite(x).all()
    np.savez_compressed(WORK / 'features.npz', train=x, available=ok, development=vx, development_available=vok)
    np.savez_compressed(WORK / 'images.npz', train=np.stack(images), development=vimages)
    save(WORK / 'rows.json', rows)
    save(OUT / 'inputs.json', {'fields': 477, 'holds': 48, 'known_creators': 6, 'class_fields': dict(Counter(r['chord'] for r in rows)),
        'feature_sha256': sha256(WORK / 'features.npz'), 'rows_sha256': sha256(WORK / 'rows.json'), 'images_sha256': sha256(WORK / 'images.npz'),
        'source_hashes': {str(p): sha256(p) for p in files}, 'code_sha256': sha256(__file__),
        'preprocessing': 'Original diagram-free prepared RGB fields; same441D encoder as original C/G/D, not double-aligned native crops',
        'limits': 'Learned heads train only on six known licensed creators. Frozen C/G/D expert retains original public-photo identity limitations. Labels are provisional visual annotations.', 'final_test_opened': False})
    print('Prepared477fields/48holds/6creators;227newjointfeatures', flush=True)


def hold_guard(reference, candidate):
    candidate = {r['id']: r for r in candidate}
    return all(candidate[r['id']]['prediction'] == r['truth'] for r in reference if r['truth'] in ('C', 'G', 'D') and r['prediction'] == r['truth'])


def prepare_board():
    from guifir_pose import GeometryEncoder
    from guifir_grid import refined_features
    parent = ROOT / 'specialists_2026_11_12'; audit = json.loads((parent / 'inputs.json').read_text())
    if (OUT / 'inputs.json').exists(): raise FileExistsError('Preserve board preparation')
    assert sha256(WORK / 'images.npz') == audit['images_sha256'] and sha256(WORK / 'features.npz') == audit['feature_sha256']
    with np.load(WORK / 'images.npz', allow_pickle=False) as z: images = np.concatenate([z['train'], z['development']])
    with np.load(WORK / 'features.npz', allow_pickle=False) as z: arrays = {k: z[k] for k in z.files}
    assets_check(); cv2.setNumThreads(2); encoder = GeometryEncoder(); values = []; availability = []; details = []
    for image in images:
        value, available, detail = encoder.encode(image)
        if available: value, _ = refined_features(image, value, detail)
        values.append(value); availability.append(available); details.append(detail)
    board = np.stack(values); availability = np.array(availability, bool)
    assert board.shape == (612, 281) and np.isfinite(board).all()
    arrays['train'] = np.c_[arrays['train'], board[:477], availability[:477]]
    arrays['development'] = np.c_[arrays['development'], board[477:], availability[477:]]
    assert arrays['train'].shape == (477, 723) and arrays['development'].shape == (135, 723)
    np.savez_compressed(WORK / 'board_features.npz', **arrays); save(WORK / 'board_details.json', details)
    OUT.mkdir(exist_ok=True)
    save(OUT / 'inputs.json', {**audit, 'feature_sha256': sha256(WORK / 'board_features.npz'),
        'parent_features_sha256': audit['feature_sha256'], 'code_sha256': sha256(__file__),
        'board_code_hashes': {p: sha256(p) for p in ('guifir_pose.py', 'guifir_grid.py')},
        'board_available_training': int(availability[:477].sum()), 'board_available_development': int(availability[477:].sum()),
        'fallback': 'Joint441features always retained; unavailable281boardfeatures zero with explicit availability flag; no cases removed',
        'limits': audit['limits'] + ' Board axes/string coordinates and visible fret intervals are estimates, not verified absolute fret numbers or physical contacts.'})
    print('Prepared joint+board723D;board availability', int(availability[:477].sum()), '/477train,', int(availability[477:].sum()), '/135development', flush=True)


def feature_columns(name):
    return {'2d': slice(0, 220), 'hybrid': slice(0, 441), 'board': slice(0, 723),
            'native_joints': slice(441, 882), 'native_board': slice(441, 1164)}[name]


def prepare_neck():
    from guifir_grid import hand_fret_profile
    from neck_reference import wire_bounds, update_features
    audit = json.loads((ROOT / 'specialists_board_2026_11_12/inputs.json').read_text())
    if (OUT / 'inputs.json').exists(): raise FileExistsError('Preserve neck-reference preparation')
    assert sha256(WORK / 'board_features.npz') == audit['feature_sha256'] and sha256(WORK / 'images.npz') == audit['images_sha256']
    with np.load(WORK / 'board_features.npz', allow_pickle=False) as z: arrays = {k: z[k] for k in z.files}
    with np.load(WORK / 'images.npz', allow_pickle=False) as z: images = np.concatenate([z['train'], z['development']])
    details = json.loads((WORK / 'board_details.json').read_text()); fields = np.concatenate([arrays['train'], arrays['development']]); references = []
    for i, (image, detail) in enumerate(zip(images, details)):
        bounds = None
        if detail.get('hand_points') is not None and 'axis' in detail:
            points = np.array(detail['hand_points']); profile = hand_fret_profile(image, points) or detail
            bounds = wire_bounds(image, points, profile)
            if bounds is not None:
                try: fields[i, 441:722] = update_features(fields[i, 441:722], points, bounds)
                except ValueError: bounds = None
        if bounds is None: fields[i, 441:722] = 0
        fields[i, 722] = float(bounds is not None); references.append(bounds)
    arrays['train'], arrays['development'] = fields[:477], fields[477:]
    np.savez_compressed(WORK / 'neck_features.npz', **arrays); save(WORK / 'neck_references.json', references)
    OUT.mkdir(exist_ok=True); save(OUT / 'inputs.json', {**audit, 'feature_sha256': sha256(WORK / 'neck_features.npz'),
        'code_sha256': sha256(__file__), 'neck_code_sha256': sha256('neck_reference.py'),
        'neck_reference_training': sum(r is not None for r in references[:477]), 'neck_reference_development': sum(r is not None for r in references[477:]),
        'fallback': 'Missing wire-bound reference zeroes board block/flag only; original joint441 and all denominators retained',
        'limits': audit['limits'] + ' Neck-border fit is geometric evidence, not a verified string/contact annotation.'})
    print('Wire-bound references', sum(r is not None for r in references[:477]), '/477train,', sum(r is not None for r in references[477:]), '/135development', flush=True)


def train(board=False, neck=False, featurefile=None, descriptors=None, cv_people=None, rowfile=None):
    if (OUT / 'declaration.json').exists(): raise FileExistsError('Preserve first specialist comparison')
    selfcheck(); audit = json.loads((OUT / 'inputs.json').read_text())
    featurefile = featurefile or WORK / ('neck_features.npz' if neck else 'board_features.npz' if board else 'features.npz')
    rowfile = rowfile or WORK / 'rows.json'
    assert sha256(featurefile) == audit['feature_sha256'] and sha256(rowfile) == audit['rows_sha256']
    rows = json.loads(rowfile.read_text()); validation, _ = inputs()
    with np.load(featurefile, allow_pickle=False) as z:
        x, available, vx, vok = z['train'], z['available'], z['development'], z['development_available']
    people = cv_people or sorted({r['instructor_id'] for r in rows}); person = np.array([r['instructor_id'] for r in rows])
    cv_mask = np.isin(person, people); cv_rows = [r for r, keep in zip(rows, cv_mask) if keep]
    cv_score = lambda p: score(cv_rows, p[cv_mask])
    family = np.array([r['chord'] in ('C', 'G', 'D') for r in rows]); mapped = [{**r, 'chord': 'cgd' if inside else 'other'} for r, inside in zip(rows, family)]
    base = cgd_probabilities(x, available); base_holds = cv_score(base)[1]['holds']
    configs = list(itertools.product(descriptors or (('hybrid', 'board') if board else ('2d', 'hybrid')), (.25, 1., 4.), (.1, 1.)))
    thresholds = (.2, .35, .5, .65, .8)
    save(OUT / 'declaration.json', {'configs': configs, 'routing_thresholds': thresholds, 'abstention_cutoff': .4,
        'folds': 'Leave each of six known creators out of learned router/remaining-head/direct-head fitting; all sibling frames stay together',
        'selection': 'Routed: preserve every OOF correct C/G/D hold from frozen expert, then maximum nine-class balanced accuracy, stronger regularization, smaller gamma. Direct: maximum OOF balanced accuracy.',
        'original_expert_sha256': sha256(CGD), 'input_sha256': audit['feature_sha256'], 'code_sha256': sha256(__file__),
        'training_fields': len(rows), 'cv_fields': len(cv_rows), 'cv_people': people,
        'kernel_code_sha256': sha256('ta_edge_experiment.py'), 'development': 'Existing exposed27holds scored only after CV selection; not a fresh final',
        'oracle': 'Truth-selected family is a diagnostic upper bound only, never a deployable accuracy claim', 'paid_compute': False})
    started = time.monotonic(); candidates = []; best_route = None; best_direct = None
    for descriptor, gamma, ridge in configs:
        columns = feature_columns(descriptor); qgate = np.zeros((len(rows), 2)); qother = np.zeros((len(rows), 6)); qdirect = np.zeros((len(rows), 10))
        for held in people:
            ti = np.flatnonzero((person != held) & available); vi = np.flatnonzero(person == held); oi = ti[~family[ti]]
            assert not set(person[ti]) & set(person[vi]) and set(rows[i]['chord'] for i in ti) == set(LABELS[:-1])
            gate = fit(x[ti, columns], [mapped[i] for i in ti], ('cgd', 'other'), ridge, gamma)
            other = fit(x[oi, columns], [rows[i] for i in oi], LABELS[3:9], ridge, gamma)
            direct = fit(x[ti, columns], [rows[i] for i in ti], LABELS[:-1], ridge, gamma)
            qgate[vi] = predict(x[vi, columns], gate); qother[vi] = predict(x[vi, columns], other); qdirect[vi, :9] = predict(x[vi, columns], direct)
        qdirect[~available] = np.eye(10)[9]
        dm, dl = cv_score(qdirect); dkey = (dm['holds']['balanced_accuracy'], ridge, -gamma)
        if best_direct is None or dkey > best_direct[0]: best_direct = (dkey, (descriptor, gamma, ridge), qdirect.copy())
        for threshold in thresholds:
            p = route(base, qother, qgate, available, threshold); m, ledger = cv_score(p); guard = hold_guard(base_holds, ledger['holds'])
            item = {'descriptor': descriptor, 'gamma': gamma, 'ridge': ridge, 'threshold': threshold, 'balanced_accuracy': m['holds']['balanced_accuracy'],
                'correct': m['holds']['correct'], 'holds': 48, 'preserves_cgd': guard, 'direct_balanced_accuracy': dm['holds']['balanced_accuracy']}
            candidates.append(item); key = (guard, m['holds']['balanced_accuracy'], ridge, -gamma, threshold)
            if best_route is None or key > best_route[0]: best_route = (key, item, p.copy(), qother.copy())
        print(descriptor, gamma, ridge, 'CVbest', best_route[1]['correct'], '/48;guard', best_route[1]['preserves_cgd'], flush=True)
    selected = best_route[1]; descriptor, gamma, ridge = selected['descriptor'], selected['gamma'], selected['ridge']; columns = feature_columns(descriptor)
    ti = np.flatnonzero(available); oi = ti[~family[ti]]
    gate = fit(x[ti, columns], [mapped[i] for i in ti], ('cgd', 'other'), ridge, gamma)
    other = fit(x[oi, columns], [rows[i] for i in oi], LABELS[3:9], ridge, gamma)
    np.savez_compressed(OUT / 'router.npz', **gate); np.savez_compressed(OUT / 'remaining.npz', **other)
    p = route(cgd_probabilities(vx, vok), predict(vx[:, columns], other), predict(vx[:, columns], gate), vok, selected['threshold'])
    metrics, ledger = score(validation, p); save(OUT / 'development_predictions.json', ledger)
    config = best_direct[1]; columns = feature_columns(config[0])
    direct = fit(x[ti, columns], [rows[i] for i in ti], LABELS[:-1], config[2], config[1]); np.savez_compressed(OUT / 'direct.npz', **direct)
    dp = np.c_[predict(vx[:, columns], direct), np.zeros(len(vx))]; dp[~vok] = np.eye(10)[9]
    dm, dl = score(validation, dp); save(OUT / 'direct_development_predictions.json', dl)
    oracle = base.copy(); oracle[~family] = np.c_[np.zeros((int((~family).sum()), 3)), best_route[3][~family], np.zeros((int((~family).sum()), 1))]; oracle[~available] = np.eye(10)[9]
    save(OUT / 'cv_predictions.json', cv_score(best_route[2])[1])
    save(OUT / 'selection.json', {'candidates': candidates, 'routed': selected, 'direct_config': config,
        'routed_cv': cv_score(best_route[2])[0], 'direct_cv': cv_score(best_direct[2])[0], 'oracle_family_cv_diagnostic': cv_score(oracle)[0],
        'routed_development': metrics, 'direct_development': dm, 'seconds': time.monotonic() - started,
        'model_hashes': {p.name: sha256(p) for p in OUT.glob('*.npz')}, 'final_test_opened': False, 'website_changed': False})
    print('Frozen selections: routed', metrics['holds']['correct'], '/27;direct', dm['holds']['correct'], '/27', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('action', choices=('prepare', 'train', 'prepare-board', 'train-board', 'prepare-neck', 'train-neck'))
    action = parser.parse_args().action
    if action.endswith('board'): OUT = ROOT / 'specialists_board_2026_11_12'
    if action.endswith('neck'): OUT = ROOT / 'specialists_neck_2026_11_12'
    {'prepare': prepare, 'train': train, 'prepare-board': prepare_board, 'train-board': lambda: train(True), 'prepare-neck': prepare_neck, 'train-neck': lambda: train(True, True)}[action]()
