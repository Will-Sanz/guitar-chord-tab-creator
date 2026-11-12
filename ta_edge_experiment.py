"""Bounded Canny/PiDiNet -> Hough -> merged/pruned lines chord experiment."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
from supervised_model import normalized, prepare_rgb, sha256
from train_basic_chords import save

ROOT = Path('results/ta_edges_2026_11_11')
WORK = Path('scratch/ta_edges_20261111')
PARENT = Path('scratch/eight_chord_teachers_20261109')
UPSTREAM = WORK / 'pidinet-master'
LABELS = ('G', 'C', 'D', 'A', 'E', 'Em', 'Am', 'Dm', 'unknown')


def merged_lines(edges, confidence):
    if edges.dtype != np.uint8 or edges.ndim != 2 or confidence.shape != edges.shape or not np.isfinite(confidence).all():
        raise ValueError('Expected finite matching grayscale edge/support images')
    h, w = edges.shape; diagonal = np.hypot(h, w)
    raw = cv2.HoughLinesP(edges, 1, np.pi / 180, max(12, round(.07 * diagonal)),
                          minLineLength=max(4, round(.06 * diagonal)), maxLineGap=max(1, round(.025 * diagonal)))
    groups = []
    if raw is not None:
        segments = raw.reshape(-1, 2, 2).astype(float)
        lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
        for line in segments[np.argsort(-lengths, kind='stable')]:
            direction = line[1] - line[0]; direction /= np.linalg.norm(direction)
            for i, old in enumerate(groups):
                axis = old[1] - old[0]; axis /= np.linalg.norm(axis)
                normal = np.array([-axis[1], axis[0]])
                projected = (line - old[0]) @ axis; extent = np.linalg.norm(old[1] - old[0])
                gap = max(0., float(projected.min()) - extent, -float(projected.max()))
                if abs(direction @ axis) >= np.cos(np.deg2rad(8)) and np.max(np.abs((line - old[0]) @ normal)) <= .012 * diagonal and gap <= .04 * diagonal:
                    points = np.concatenate([old, line]).astype(np.float32)
                    vx, vy, cx, cy = cv2.fitLine(points, cv2.DIST_L2, 0, .01, .01).ravel()
                    u = np.array([vx, vy]); center = np.array([cx, cy]); t = (points - center) @ u
                    groups[i] = np.stack([center + u * t.min(), center + u * t.max()]); break
            else:
                groups.append(line)
    ranked = []
    for line in groups:
        length = np.linalg.norm(line[1] - line[0])
        mask = np.zeros_like(edges); cv2.line(mask, tuple(np.rint(line[0]).astype(int)), tuple(np.rint(line[1]).astype(int)), 255, 3)
        support = float(confidence[mask > 0].mean()) if mask.any() else 0.
        center = 1 - min(1., np.linalg.norm(line.mean(0) - [w / 2, h / 2]) / (diagonal / 2))
        ranked.append((.5 * length / diagonal + .4 * support + .1 * center, line))
    ranked.sort(key=lambda p: -p[0])
    retained = ranked[:len(ranked) - int(len(ranked) * .1)]
    raster = np.zeros((h, w, 3), np.uint8)
    for _, line in retained:
        cv2.line(raster, tuple(np.rint(line[0]).astype(int)), tuple(np.rint(line[1]).astype(int)), (255, 255, 255), 1, cv2.LINE_AA)
    return raster, {'raw': 0 if raw is None else len(raw), 'merged': len(groups), 'retained': len(retained)}


def pidinet(device):
    import torch
    spec = importlib.util.spec_from_file_location('ta_pidinet_models', UPSTREAM / 'models/__init__.py', submodule_search_locations=[str(UPSTREAM / 'models')])
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    from ta_pidinet_models.convert_pidinet import convert_pidinet
    args = SimpleNamespace(config='carv4', sa=True, dil=True)
    original = module.pidinet(args).eval()
    net = module.pidinet_converted(args)
    checkpoint = torch.load(UPSTREAM / 'trained_models/table5_pidinet.pth', map_location='cpu', weights_only=True)
    state = checkpoint['state_dict']
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    original.load_state_dict(state, strict=True)
    net.load_state_dict(convert_pidinet({k: v.clone() for k, v in state.items()}, args.config), strict=True)
    # Upstream's equivalent vanilla convolutions support MPS; verify before use.
    with torch.inference_mode():
        probe = torch.from_numpy(np.random.default_rng(581).normal(size=(1, 3, 64, 64)).astype(np.float32))
        np.testing.assert_allclose(net.eval()(probe)[-1].numpy(), original(probe)[-1].numpy(), atol=1e-5, rtol=1e-4)
    return net.eval().to(device)


def load_data():
    from eight_chord_teachers import verify_inputs
    from ta_chords_experiment import load_inputs
    from joint_graph_experiment import DATA, photo
    verify_inputs()
    rows = json.loads((PARENT / 'rows.json').read_text())
    with np.load(PARENT / 'inputs.npz', allow_pickle=False) as z:
        images = list(z['images'])
    for r in rows:
        r['benchmark'] = {'train': 'train', 'development': 'released', 'new_pilot': 'good_guitarist'}[r['split']]
    marty = Path('scratch/marty_chord_check_20261109')
    receipt = json.loads(Path('results/eight_chord_centered_2026_11_09/marty_inputs.json').read_text())
    assert sha256(marty / 'inputs.npz') == receipt['inputs_sha256'] and sha256(marty / 'rows.json') == receipt['rows_sha256']
    with np.load(marty / 'inputs.npz', allow_pickle=False) as z:
        images.extend(z['images'])
    rows.extend({**r, 'benchmark': 'marty'} for r in json.loads((marty / 'rows.json').read_text()))
    old_rows, old_images, _ = load_inputs(DATA, 'evaluation'); images.extend(old_images)
    rows.extend({**r, 'benchmark': {'external': 'tutorial', 'secondary': 'will', 'hf_test': 'hf'}[r['split']]} for r in old_rows)
    manifest = json.loads(Path('results/finger_fret_full_2026_11_08/manifest.json').read_text())
    for r in manifest:
        if r.get('chord') == 'F':
            images.append(photo(r))
            rows.append({**r, 'chord': 'F', 'benchmark': 'f_photo_' + r['split'], 'corpus': 'albert',
                         'instructor_id': 'albert_unresolved', 'group': r['scene_group'], 'hold_id': 'photo_' + r['scene_group']})
    return rows, np.stack(images)


def extract():
    import torch
    from supervised_train import pretrained
    from basic_chords_rgb import BACKBONE, BACKBONE_SHA
    import eight_chord_neural as neural
    if (WORK / 'features.npz').exists():
        raise FileExistsError('Keep first feature cache')
    torch.set_num_threads(4); cv2.setNumThreads(2)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    rows, images = load_data(); assert sha256(BACKBONE) == BACKBONE_SHA
    edge = pidinet(device); rgb = pretrained(BACKBONE).eval().to(device)
    retained, _ = neural.load_checkpoint('results/eight_chord_teachers_2026_11_09/finetuned.pt'); retained.to(device)
    feats = defaultdict(list); diagnostics = defaultdict(list); gallery = []; started = time.perf_counter()
    with torch.inference_mode():
        for s in range(0, len(images), 16):
            batch = images[s:s + 16]; x = torch.from_numpy(normalized(batch)).to(device)
            soft = edge(x)[-1][:, 0].cpu().numpy()
            feats['rgb'].append(rgb.features(x).mean((2, 3)).cpu().numpy())
            feats['model7_features'].append(retained.features(x).mean((2, 3)).cpu().numpy())
            feats['model7_probabilities'].append(retained(x).softmax(1).cpu().numpy())
            rasters = {'canny': [], 'pidinet': []}
            for k, im in enumerate(batch):
                canny = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (5, 5), 1), 50, 150)
                for kind, binary, support in [('canny', canny, canny / 255.), ('pidinet', (soft[k] >= .3).astype(np.uint8) * 255, soft[k])]:
                    raster, counts = merged_lines(binary, support); rasters[kind].append(raster); diagnostics[kind].append(counts)
                if len(gallery) < 16 and rows[s + k]['benchmark'] == 'train':
                    gallery.append(np.concatenate([im, np.repeat(canny[..., None], 3, axis=2), np.repeat((soft[k] * 255).astype(np.uint8)[..., None], 3, axis=2), rasters['canny'][-1], rasters['pidinet'][-1]], axis=1))
            for kind, ims in rasters.items():
                xx = torch.from_numpy(normalized(np.stack(ims))).to(device)
                feats[kind].append(rgb.features(xx).mean((2, 3)).cpu().numpy())
            if s % 256 == 0:
                print('features', s, '/', len(images), 'elapsed', round(time.perf_counter() - started), flush=True)
    np.savez_compressed(WORK / 'features.npz', **{k: np.concatenate(v) for k, v in feats.items()})
    np.savez_compressed(WORK / 'inputs.npz', images=images); save(WORK / 'rows.json', rows)
    cv2.imwrite(str(WORK / 'line_gallery.jpg'), cv2.cvtColor(np.concatenate(gallery), cv2.COLOR_RGB2BGR))
    save(ROOT / 'data_audit.json', {'rows_sha256': sha256(WORK / 'rows.json'), 'inputs_sha256': sha256(WORK / 'inputs.npz'),
        'features_sha256': sha256(WORK / 'features.npz'), 'counts': dict(Counter(r['benchmark'] for r in rows)),
        'f_source_labels': dict(Counter(r['benchmark'] for r in rows if r.get('source_chord') == 'F')),
        'seconds': time.perf_counter() - started, 'device': str(device), 'protocol_sha256': sha256(ROOT / 'PROTOCOL.md'),
        'pidinet_sha256': sha256(UPSTREAM / 'trained_models/table5_pidinet.pth'), 'imagenet_sha256': BACKBONE_SHA,
        'line_counts': {k: {q: float(np.mean([r[q] for r in v])) for q in ('raw', 'merged', 'retained')} for k, v in diagnostics.items()}})


def fit(x, rows, labels, regularization, gamma=1.):
    from scipy.linalg import cho_factor, cho_solve
    from joint_graph_experiment import weights, distance
    if not np.isfinite(gamma) or gamma <= 0: raise ValueError('Expected positive finite kernel width')
    w = weights(rows); mean = np.average(x, axis=0, weights=w)
    std = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w)).clip(.05)
    z = ((x - mean) / std).clip(-12, 12).astype(np.float64)
    target = np.eye(len(labels))[[labels.index(r['chord']) for r in rows]]
    kernel = np.exp(-gamma * distance(z, z)); kernel.flat[::len(z) + 1] += regularization / w
    coef = cho_solve(cho_factor(kernel, lower=True), target)
    assert np.isfinite(coef).all()
    return {'mean': mean, 'std': std, 'centers': z, 'coef': coef, 'labels': np.array(labels), 'regularization': np.array(regularization), 'gamma': np.array(gamma)}


def predict(x, state):
    from joint_graph_experiment import distance
    z = ((x - state['mean']) / state['std']).clip(-12, 12)
    p = np.maximum(np.exp(-float(state.get('gamma', 1.)) * distance(z, state['centers'])) @ state['coef'], 0)
    p[p.sum(1) == 0] = 1
    return p / p.sum(1, keepdims=True)


def records(rows, p, labels):
    grouped = defaultdict(list)
    for i, r in enumerate(rows):
        # Photos and Will frames keep their original evaluation units.
        key = r.get('hold_id') if r['benchmark'] not in ('will', 'hf') else None
        grouped[key or str(i)].append(i)
    result = []
    for group, ids in grouped.items():
        if len({rows[i]['chord'] for i in ids}) != 1:
            raise ValueError('Mixed labels in evaluation hold')
        q = p[ids].mean(0); label = labels[int(q.argmax())] if q.max() >= .4 else 'unknown'
        result.append({'id': group, 'truth': rows[ids[0]]['chord'], 'prediction': label, 'samples': len(ids), 'probabilities': q.tolist()})
    return result


def summarize(ledger, labels):
    matrix = np.zeros((len(labels), len(labels)), int)
    for r in ledger:
        matrix[labels.index(r['truth']), labels.index(r['prediction'])] += 1
    support = matrix.sum(1); correct = matrix.diagonal()
    return {'correct': int(correct.sum()), 'total': int(matrix.sum()), 'accuracy': float(correct.sum() / max(1, matrix.sum())),
        'balanced_accuracy': float(np.mean(correct[support > 0] / support[support > 0])), 'confusion': matrix.tolist(),
        'per_class': {c: {'correct': int(correct[i]), 'total': int(support[i])} for i, c in enumerate(labels)}}


def compare(nine=False):
    output = ROOT / ('nine' if nine else 'eight'); output.mkdir(exist_ok=True)
    if (output / 'results.json').exists():
        raise FileExistsError('Preserve first comparison')
    audit = json.loads((ROOT / 'data_audit.json').read_text())
    for f in ('rows.json', 'features.npz'):
        assert sha256(WORK / f) == audit[f.split('.')[0] + '_sha256']
    rows = json.loads((WORK / 'rows.json').read_text())
    labels = LABELS[:-1] + ('F', 'unknown') if nine else LABELS
    if nine:
        rows = nine_rows(rows)
    with np.load(WORK / 'features.npz', allow_pickle=False) as z:
        features = {k: z[k] for k in z.files}
    train = training_indices(rows, nine)
    validation = np.array([i for i in train if rows[i].get('corpus') == 'justin_sandercoe'] +
                          ([i for i, r in enumerate(rows) if r['benchmark'] == 'f_photo_valid'] if nine else []))
    fitting = np.setdiff1d(train, validation)
    # A whole instructor is held out; no correlated frames cross the selection split.
    assert not ({rows[i].get('hold_id') for i in fitting} & {rows[i].get('hold_id') for i in validation})
    branches = {'rgb': features['rgb'], 'canny_lines': features['canny'], 'pidinet_lines': features['pidinet'],
        'rgb_canny': np.c_[features['rgb'], features['canny']], 'rgb_pidinet': np.c_[features['rgb'], features['pidinet']]}
    if nine:
        branches = {'rgb': features['rgb'], 'model7_features': features['model7_features']}
    results, ledger, selection, probabilities = {}, {}, {}, {}
    for name, x in branches.items():
        choices = []
        for regularization in (.1, 1., 10.):
            state = fit(x[fitting], [rows[i] for i in fitting], labels, regularization)
            rr = records([rows[i] for i in validation], predict(x[validation], state), labels)
            metric = summarize(rr, labels); choices.append((metric['balanced_accuracy'], regularization, metric))
        chosen = max(choices, key=lambda c: (c[0], c[1])); selection[name] = {'regularization': chosen[1], 'validation': [c[2] for c in choices]}
        state = fit(x[train], [rows[i] for i in train], labels, chosen[1]); np.savez_compressed(output / (name + '.npz'), **state)
        probabilities[name] = predict(x, state)
        print('fitted', name, 'validation balanced accuracy', round(chosen[0], 3), flush=True)
    selection['primary'] = max(branches, key=lambda name: (max(s['balanced_accuracy'] for s in selection[name]['validation']), -list(branches).index(name)))
    save(output / 'selection.json', selection)
    save(output / 'freeze.json', {'checkpoints': {p.name: sha256(p) for p in output.glob('*.npz')}, 'selection_sha256': sha256(output / 'selection.json'), 'labels': labels})
    baseline = features['model7_probabilities']
    if nine:
        baseline = np.c_[baseline[:, :-1], np.zeros(len(rows)), baseline[:, -1]]
    probabilities['retained_model7'] = baseline
    for name, p in probabilities.items():
        ledger[name], results[name] = {}, {}
        scopes = sorted({r['benchmark'] for r in rows} - {'train', 'f_photo_train', 'f_photo_valid'})
        for scope in scopes:
            if not nine and scope.startswith('f_photo'):
                continue
            ids = [i for i, r in enumerate(rows) if r['benchmark'] == scope]
            rr = records([rows[i] for i in ids], p[ids], labels); ledger[name][scope] = rr
            results[name][scope] = summarize(rr, labels)
        print(name, {k: f'{v["correct"]}/{v["total"]}' for k, v in results[name].items()}, flush=True)
    save(output / 'results.json', results); save(output / 'predictions.json', ledger)


def nine_rows(rows):
    # The teaching audit explicitly identifies Owen's other-chord example as F.
    return [{**r, 'chord': 'F' if r.get('source_chord') == 'F' or
             (r.get('corpus') == 'owen_gmm' and r['chord'] == 'unknown') else r['chord']} for r in rows]


def training_indices(rows, nine):
    with np.load(WORK / 'inputs.npz', allow_pickle=False) as z:
        hashes = [hashlib.sha256(im.tobytes()).hexdigest() for im in z['images']]
    candidates = [i for i, r in enumerate(rows) if r['benchmark'] == 'train' or (nine and r['benchmark'] == 'f_photo_train')]
    candidate_set = set(candidates)
    reserved = {h for i, h in enumerate(hashes) if i not in candidate_set and (nine or not rows[i]['benchmark'].startswith('f_photo'))}
    seen, kept = {}, []
    for i in candidates:
        h = hashes[i]
        if h in reserved:
            raise ValueError('Training image overlaps a reserved evaluation input')
        if h in seen:
            if seen[h] != rows[i]['chord']:
                raise ValueError('Contradictory identical training inputs')
            continue
        seen[h] = rows[i]['chord']; kept.append(i)
    return np.array(kept)


def f_route(base, nine, threshold):
    out = np.c_[base[:, :-1], np.zeros(len(base)), base[:, -1]]
    use = (nine.argmax(1) == 8) & (nine[:, 8] >= threshold)
    out[use] = np.eye(10)[8]
    return out, use


def gate():
    output = ROOT / 'nine_f_route'; output.mkdir(exist_ok=True)
    if (output / 'results.json').exists():
        raise FileExistsError('Preserve first F route')
    labels = LABELS[:-1] + ('F', 'unknown')
    rows = nine_rows(json.loads((WORK / 'rows.json').read_text()))
    with np.load(WORK / 'features.npz', allow_pickle=False) as z:
        x, base = z['model7_features'], z['model7_probabilities']
    source = ROOT / 'nine/model7_features.npz'
    assert sha256(source) == json.loads((ROOT / 'nine/freeze.json').read_text())['checkpoints'][source.name]
    with np.load(source, allow_pickle=False) as z:
        state = {k: z[k] for k in z.files}
    p = predict(x, state)
    valid = np.array([i for i, r in enumerate(rows) if (r['benchmark'] == 'train' and r.get('corpus') == 'justin_sandercoe') or r['benchmark'] == 'f_photo_valid'])
    truth = np.array([labels.index(rows[i]['chord']) for i in valid]); baseline = base[valid].argmax(1)
    baseline[baseline == 8] = 9
    old_correct = (baseline == truth) & (truth != 8)
    choices = []
    for threshold in (.4, .5, .6, .7, .8, .9, .95, .99, 1.01):
        q, use = f_route(base[valid], p[valid], threshold); pred = q.argmax(1); pred[q.max(1) < .4] = 9
        choices.append({'threshold': threshold, 'preserved': bool(np.all(pred[old_correct] == truth[old_correct])),
                        'f_correct': int(np.sum((truth == 8) & (pred == 8))), 'overrides': int(use.sum())})
    eligible = [c for c in choices if c['preserved'] and c['f_correct'] > 0]
    chosen = max(eligible, key=lambda c: (c['f_correct'], -c['overrides'], c['threshold'])) if eligible else choices[-1]
    save(output / 'freeze.json', {'selected': chosen, 'validation_candidates': choices, 'f_detector_sha256': sha256(source),
         'baseline_sha256': sha256('results/eight_chord_teachers_2026_11_09/finetuned.pt'), 'code_sha256': sha256(__file__)})
    q, use = f_route(base, p, chosen['threshold']); results, ledger = {}, {}
    for scope in ('good_guitarist', 'marty', 'released', 'tutorial', 'will', 'hf', 'f_photo_test'):
        ids = [i for i, r in enumerate(rows) if r['benchmark'] == scope]
        rr = records([rows[i] for i in ids], q[ids], labels); ledger[scope] = rr
        results[scope] = {**summarize(rr, labels), 'f_override_frames': int(use[ids].sum())}
    save(output / 'results.json', results); save(output / 'predictions.json', ledger)
    print('F route', chosen, {k: f'{v["correct"]}/{v["total"]}' for k, v in results.items()}, flush=True)


def selfcheck():
    blank = np.zeros((224, 224), np.uint8)
    raster, counts = merged_lines(blank, blank.astype(float)); assert not raster.any() and counts['retained'] == 0
    edges = blank.copy(); cv2.line(edges, (20, 60), (200, 60), 255, 1); cv2.line(edges, (20, 120), (200, 120), 255, 1)
    raster, counts = merged_lines(edges, edges / 255.)
    assert counts['retained'] >= 2 and raster[60, 50].max() > 0 and raster[120, 150].max() > 0
    assert counts['retained'] == counts['merged'] - int(counts['merged'] * .1)
    labels = ('C', 'D', 'unknown'); rows = [{'benchmark': 'will', 'chord': c} for c in ('C', 'D')]
    rr = records(rows, np.array([[.8, .1, .1], [.1, .8, .1]]), labels)
    assert summarize(rr, labels)['correct'] == 2
    base = np.array([[.8, .1, 0, 0, 0, 0, 0, 0, .1]])
    f = np.eye(10)[8:9]
    q, use = f_route(base, f, .9); assert use[0] and q.argmax(1)[0] == 8
    q, use = f_route(base, f, 1.01); assert not use[0] and q.argmax(1)[0] == 0
    print('Line extraction and evaluation-unit checks passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('command', choices=('selfcheck', 'extract', 'eight', 'nine', 'gate'))
    args = parser.parse_args()
    {'selfcheck': selfcheck, 'extract': extract, 'eight': compare, 'nine': lambda: compare(True), 'gate': gate}[args.command]()
