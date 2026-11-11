"""Balanced, source-disjoint nine-chord pilot with one bounded adaptation."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from nine_chord_model import NineChordModel, LABELS
from nine_chord_followup import network, probabilities
from predict import crop_roi
from supervised_model import prepare_rgb, normalized, sha256
from ta_edge_experiment import records, summarize
from train_basic_chords import save

WORK = Path('scratch/balanced_nine_20261111')
ROOT = Path('results/balanced_nine_2026_11_11')
SOURCES = {
    'couch': {'video_id': 'Qan-YF9vXbc', 'role': 'adaptation', 'performer': 'Guitar Couch Lessons',
        'windows': {'G': 1000., 'C': 410., 'D': 750., 'A': 866.5, 'E': 245., 'Em': 299., 'Am': 90., 'Dm': 615., 'F': 1117.}},
    'fitchett': {'video_id': '-qCZ222hZa8', 'role': 'final', 'performer': 'Mark Fitchett',
        'windows': {'G': 175., 'C': 58., 'D': 86., 'A': 32., 'E': 116., 'Em': 253., 'Am': 201., 'Dm': 230., 'F': 145.}},
    'nutrition': {'video_id': 'E0IwtVlRDcw', 'role': 'final', 'performer': 'Matthew Stuart',
        'windows': {'G': 820., 'C': 760., 'D': 290., 'A': 130., 'E': 246., 'Em': 439., 'Am': 416., 'Dm': 495., 'F': 1130.}}
}


def roi(source, chord):
    if source == 'fitchett':
        return (.22, .34, .79, .84)
    if source == 'nutrition':
        return (.10, .12, .73, .97)
    return (.55, .47, .91, .90) if chord in ('Em', 'Dm', 'F') else (.50, .50, .90, .97)


def prepare():
    if (ROOT / 'input_freeze.json').exists():
        raise FileExistsError('Keep first admitted inputs')
    rows, images, sources, gallery = [], [], {}, []
    for name, source in SOURCES.items():
        path = next(p for p in WORK.glob(name + '.*') if p.suffix in ('.mp4', '.webm', '.mkv'))
        meta = json.loads((WORK / (name + '.info.json')).read_text())
        assert meta['id'] == source['video_id']
        sources[name] = {**source, 'url': 'https://www.youtube.com/watch?v=' + source['video_id'],
                         'video_sha256': sha256(path), 'metadata_sha256': sha256(WORK / (name + '.info.json'))}
        cap = cv2.VideoCapture(str(path))
        try:
            for chord, start in source['windows'].items():
                preview = []
                for sample in range(5):
                    seconds = start + sample / 5
                    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000); ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f'Undecodable admitted input: {name}/{chord}/{seconds}')
                    crop, _ = crop_roi(frame, roi(name, chord)); im = prepare_rgb(crop)
                    rows.append({'source': name, 'role': source['role'], 'chord': chord, 'seconds': seconds,
                                 'benchmark': name, 'hold_id': name + '_' + chord, 'roi': list(roi(name, chord)),
                                 'corpus': name, 'instructor_id': name, 'group': name + '_' + chord})
                    images.append(im)
                    if sample in (0, 4):
                        tile = im.copy(); cv2.putText(tile, f'{name} {chord} {seconds:.1f}', (3, 15), 0, .35, (255, 0, 0), 1); preview.append(tile)
                gallery.append(np.concatenate(preview, axis=1))
        finally:
            cap.release()
    assert Counter((r['source'], r['chord']) for r in rows) == Counter({(s, c): 5 for s in SOURCES for c in LABELS[:-1]})
    array = np.stack(images); hashes = [__import__('hashlib').sha256(im.tobytes()).hexdigest() for im in array]
    assert len(set(hashes)) == len(hashes), 'Duplicate new-source frames need review'
    with np.load('scratch/ta_edges_20261111/inputs.npz', allow_pickle=False) as z:
        old = {__import__('hashlib').sha256(im.tobytes()).hexdigest() for im in z['images']}
    assert not set(hashes) & old, 'New-source input overlaps existing data'
    np.savez_compressed(WORK / 'inputs.npz', images=array); save(WORK / 'rows.json', rows)
    save(ROOT / 'admitted_sources.json', sources)
    save(ROOT / 'input_freeze.json', {'inputs_sha256': sha256(WORK / 'inputs.npz'), 'rows_sha256': sha256(WORK / 'rows.json'),
         'sources_sha256': sha256(ROOT / 'admitted_sources.json'), 'protocol_sha256': sha256(ROOT / 'PROTOCOL.md'),
         'frames': len(rows), 'holds': 27, 'final_holds': 18, 'exact_overlap_with_existing_cache': False, 'review_status': 'Review exact crop gallery before scoring'})
    cv2.imwrite(str(WORK / 'admitted_review.jpg'), cv2.cvtColor(np.concatenate([np.concatenate(gallery[i:i+3], axis=1) for i in range(0, len(gallery), 3)]), cv2.COLOR_RGB2BGR))
    print('Prepared 27 holds / 135 frames without classifier inference.', flush=True)


def inputs():
    freeze = json.loads((ROOT / 'input_freeze.json').read_text())
    assert sha256(WORK / 'inputs.npz') == freeze['inputs_sha256'] and sha256(WORK / 'rows.json') == freeze['rows_sha256']
    with np.load(WORK / 'inputs.npz', allow_pickle=False) as z:
        images = z['images']
    return json.loads((WORK / 'rows.json').read_text()), images


def diagnostic():
    path = Path('results/ta_edges_2026_11_11/nine_finetune/model.pt')
    assert sha256(path) == json.loads((path.parent / 'freeze.json').read_text())['model_sha256']
    model = network(); checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    assert tuple(checkpoint['metadata']['labels']) == LABELS
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model.eval()


def score(rows, p):
    hold = records(rows, p, LABELS)
    frames = [{'id': r['hold_id'] + '_' + str(r['seconds']), 'truth': r['chord'],
               'prediction': LABELS[int(q.argmax())] if q.max() >= .4 else 'unknown', 'probabilities': q.tolist()} for r, q in zip(rows, p)]
    return {'holds': summarize(hold, LABELS), 'frames': summarize(frames, LABELS)}, {'holds': hold, 'frames': frames}


def baseline():
    if (ROOT / 'adaptation_baseline.json').exists():
        raise FileExistsError('Preserve first failure analysis')
    torch.set_num_threads(4); device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    rows, images = inputs(); ids = [i for i, r in enumerate(rows) if r['role'] == 'adaptation']
    results, ledger = {}, {}
    for name, model in [('deployed_control', NineChordModel()), ('existing_nine_diagnostic', diagnostic())]:
        model.to(device); p = probabilities(model, images[ids], device)
        metric, rr = score([rows[i] for i in ids], p); results[name] = metric; ledger[name] = rr
        print(name, metric['holds']['correct'], '/', metric['holds']['total'], metric['holds']['per_class'], flush=True)
    save(ROOT / 'adaptation_baseline.json', results); save(ROOT / 'adaptation_predictions.json', ledger)


def fit():
    from chord_geometry import affine_view
    from joint_graph_experiment import weights
    from supervised_train import cpu_state
    from ta_edge_experiment import nine_rows, training_indices
    if (ROOT / 'candidate.pt').exists():
        raise FileExistsError('Preserve the one bounded fit')
    if not json.loads((ROOT / 'input_review.json').read_text())['admitted']:
        raise ValueError('Review exact inputs before fitting')
    torch.set_num_threads(4); cv2.setNumThreads(2); torch.manual_seed(581)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    new_rows, new_images = inputs(); adapt = [i for i, r in enumerate(new_rows) if r['role'] == 'adaptation']
    old_work = Path('scratch/ta_edges_20261111'); audit = json.loads(Path('results/ta_edges_2026_11_11/data_audit.json').read_text())
    assert sha256(old_work / 'inputs.npz') == audit['inputs_sha256'] and sha256(old_work / 'rows.json') == audit['rows_sha256']
    old_rows = nine_rows(json.loads((old_work / 'rows.json').read_text())); ids = training_indices(old_rows, True)
    with np.load(old_work / 'inputs.npz', allow_pickle=False) as z:
        images = np.concatenate([z['images'][ids], new_images[adapt]])
    rows = [old_rows[i] for i in ids] + [new_rows[i] for i in adapt]
    import hashlib
    train_hashes = {hashlib.sha256(im.tobytes()).hexdigest() for im in images}
    final_hashes = {hashlib.sha256(im.tobytes()).hexdigest() for r, im in zip(new_rows, new_images) if r['role'] == 'final'}
    assert not train_hashes & final_hashes
    failures = json.loads((ROOT / 'adaptation_baseline.json').read_text())['deployed_control']['holds']['per_class']
    missed = [c for c in LABELS[:-1] if failures[c]['correct'] < failures[c]['total']]
    w = weights(rows).astype(np.float32) * np.array([2. if r['chord'] in missed else 1. for r in rows], np.float32); w /= w.mean()
    targets = np.array([LABELS.index(r['chord']) for r in rows])
    model = diagnostic().to(device)
    for parameter in model.features[:14].parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW([{'params': model.features[14:].parameters(), 'lr': .00005},
                                  {'params': model.classifier.parameters(), 'lr': .0002}], weight_decay=.001)
    rng = np.random.default_rng(581); started = time.perf_counter(); history = []
    save(ROOT / 'training_declaration.json', {'protocol_sha256': sha256(ROOT / 'PROTOCOL.md'), 'input_freeze_sha256': sha256(ROOT / 'input_freeze.json'),
         'parent_sha256': sha256('results/ta_edges_2026_11_11/nine_finetune/model.pt'), 'epochs': 4, 'seed': 581,
         'classes': dict(Counter(r['chord'] for r in rows)), 'training_fields': len(rows), 'adaptation_fields': len(adapt),
         'upweighted_failures': missed, 'final_performers_excluded': True, 'exact_pixel_overlap_with_final': False})
    for epoch in range(1, 5):
        order = rng.permutation(len(rows)); total = 0.
        for s in range(0, len(order), 32):
            index = order[s:s + 32]; batch = []
            for j in index:
                im, _ = affine_view(images[j], rng.uniform(-8, 8), rng.uniform(.9, 1), rng.uniform(-1, 1, 2))
                im = ((im.astype(np.float32) - 128) * rng.uniform(.8, 1.2) + 128 + rng.uniform(-15, 15)).clip(0, 255).astype(np.uint8)
                if rng.random() < .25:
                    im = np.repeat(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)
                batch.append(im)
            x = torch.from_numpy(normalized(np.stack(batch))).to(device)
            y = torch.from_numpy(targets[index]).long().to(device); weight = torch.from_numpy(w[index]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = (torch.nn.functional.cross_entropy(model(x), y, reduction='none') * weight).mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite adaptation loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
            total += float(loss.detach().cpu()) * len(index)
        history.append({'epoch': epoch, 'loss': total / len(rows), 'seconds': time.perf_counter() - started})
        save(ROOT / 'training_history.json', history); print('epoch', epoch, history[-1], flush=True)
    torch.save({'metadata': {'architecture': 'mobilenet_v2.linear10_nine_v1', 'labels': LABELS, 'epochs': 4}, 'state_dict': cpu_state(model)}, ROOT / 'candidate.pt')
    # Reload parity catches incomplete checkpoint writes before the final test opens.
    restored = network().to(device); restored.load_state_dict(torch.load(ROOT / 'candidate.pt', map_location='cpu', weights_only=True)['state_dict'])
    np.testing.assert_allclose(probabilities(model, images[:8], device), probabilities(restored.eval(), images[:8], device), atol=1e-6)
    save(ROOT / 'candidate_freeze.json', {'candidate_sha256': sha256(ROOT / 'candidate.pt'), 'training_declaration_sha256': sha256(ROOT / 'training_declaration.json'),
         'code_sha256': sha256(__file__), 'protocol_sha256': sha256(ROOT / 'PROTOCOL.md'), 'device': str(device),
         'seconds': time.perf_counter() - started, 'frozen_before_final_inference': True})


def final():
    if (ROOT / 'final_results.json').exists():
        raise FileExistsError('Preserve first final-source comparison')
    freeze = json.loads((ROOT / 'candidate_freeze.json').read_text())
    assert sha256(ROOT / 'candidate.pt') == freeze['candidate_sha256']
    torch.set_num_threads(4); device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    rows, images = inputs(); ids = [i for i, r in enumerate(rows) if r['role'] == 'final']
    candidate = network(); candidate.load_state_dict(torch.load(ROOT / 'candidate.pt', map_location='cpu', weights_only=True)['state_dict'])
    results, ledger = {}, {}
    models = [('deployed_control', NineChordModel()), ('existing_nine_diagnostic', diagnostic()), ('adapted_candidate', candidate.eval())]
    for name, model in models:
        model.to(device); p = probabilities(model, images[ids], device); rr = [rows[i] for i in ids]
        results[name], ledger[name] = {}, {}
        for source in ('fitchett', 'nutrition', 'balanced_final'):
            selection = [j for j, r in enumerate(rr) if source == 'balanced_final' or r['source'] == source]
            m, prediction_rows = score([rr[j] for j in selection], p[selection]); results[name][source] = m; ledger[name][source] = prediction_rows
        print(name, {k: f'{v["holds"]["correct"]}/{v["holds"]["total"]}' for k, v in results[name].items()}, flush=True)
    base, new = results['deployed_control'], results['adapted_candidate']
    gates = {'overall_improved': new['balanced_final']['holds']['correct'] > base['balanced_final']['holds']['correct'],
             'neither_final_performer_regressed': all(new[s]['holds']['correct'] >= base[s]['holds']['correct'] for s in ('fitchett', 'nutrition')),
             'recognized_chords_preserved': all(new['balanced_final']['holds']['per_class'][c]['correct'] >= base['balanced_final']['holds']['per_class'][c]['correct'] for c in LABELS[:-1])}
    save(ROOT / 'final_results.json', results); save(ROOT / 'final_predictions.json', ledger)
    save(ROOT / 'decision.json', {'gates': gates, 'new_source_improvement_passed': all(gates.values()), 'website_promoted': False,
         'reason': 'Historical regression checks also required before promotion; no final-source retuning permitted.'})


def selfcheck():
    rows = [{'benchmark': 'fixture', 'hold_id': str(i), 'seconds': j / 5, 'chord': c} for i, c in enumerate(LABELS[:-1]) for j in range(5)]
    p = np.repeat(np.eye(len(LABELS))[:-1], 5, axis=0)
    metric, _ = score(rows, p); assert metric['holds']['correct'] == metric['holds']['total'] == 9 and metric['frames']['total'] == 45
    constant = np.repeat(np.eye(len(LABELS))[:1], len(rows), axis=0)
    metric, _ = score(rows, constant); assert metric['holds']['correct'] == 1
    metric, _ = score(rows, np.full_like(p, .1)); assert metric['holds']['correct'] == 0
    assert set(SOURCES['fitchett']['windows']) == set(SOURCES['nutrition']['windows']) == set(LABELS[:-1])
    print('Balanced denominators, constant control and unknown rejection checks passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('command', choices=('prepare', 'baseline', 'fit', 'final', 'selfcheck'))
    args = parser.parse_args(); {'prepare': prepare, 'baseline': baseline, 'fit': fit, 'final': final, 'selfcheck': selfcheck}[args.command]()
