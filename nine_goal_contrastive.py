"""Balanced training of the retained encoder; inference remains RGB only."""
from collections import Counter
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from balanced_nine import score, selfcheck as balanced_selfcheck
from chord_geometry import affine_view
from joint_graph_experiment import weights
from nine_chord_followup import LABELS, probabilities
from nine_goal_spatial import dataset
from nine_goal_train import network, WORK
from supervised_model import normalized, sha256
from supervised_train import cpu_state
from train_basic_chords import save

OUT = Path('results/nine_goal_2026_11_11/contrastive')


def contrastive_loss(embedding, target):
    z = torch.nn.functional.normalize(embedding, dim=1)
    same = target[:, None] == target[None, :]
    diagonal = torch.eye(len(target), dtype=torch.bool, device=target.device)
    positive = same & ~diagonal & (target[:, None] != 9)
    if not positive.any(): return embedding.sum() * 0
    similarity = (z @ z.T / .1).masked_fill(diagonal, -10000.)
    log_probability = similarity - similarity.logsumexp(1, keepdim=True)
    return -(log_probability * positive).sum() / positive.sum()


def selfcheck():
    balanced_selfcheck()
    target = torch.arange(9).repeat_interleave(2); ideal = torch.eye(9).repeat_interleave(2, 0)
    wrong = ideal.clone(); wrong[1::2] = torch.roll(torch.eye(9), 1, 0)
    assert contrastive_loss(ideal, target) < contrastive_loss(wrong, target)
    assert contrastive_loss(torch.ones(2, 9), torch.full((2,), 9)).item() == 0
    assert torch.isfinite(contrastive_loss(torch.ones_like(ideal), target))


def main(public_photos=False, minor_f=False):
    global OUT
    assert not (public_photos and minor_f)
    ce_only = public_photos or minor_f
    if public_photos: OUT = OUT.parent / 'convnext_public_photos'
    if minor_f: OUT = OUT.parent / 'convnext_minor_f'
    OUT.mkdir(exist_ok=True)
    if (OUT / 'history.json').exists(): raise FileExistsError('Preserve first cross-performer fit')
    selfcheck(); torch.set_num_threads(2); cv2.setNumThreads(2); torch.manual_seed(581)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    if device.type != 'mps': raise RuntimeError('Use local GPU for training')
    rows, images, validation, vimages = dataset()
    receipt = json.loads((OUT.parent / 'andy_F_freeze.json').read_text()); review = json.loads((OUT.parent / 'andy_F_review.json').read_text())
    cache, rowfile = WORK / 'andy_F_inputs.npz', WORK / 'andy_F_rows.json'
    assert review['admitted'] and review['inputs_sha256'] == receipt['inputs_sha256'] == sha256(cache)
    assert sha256(rowfile) == receipt['rows_sha256']
    extra = json.loads(rowfile.read_text())
    with np.load(cache, allow_pickle=False) as z: new = z['images']
    assert len(extra) == len(new) == 10 and all(r['chord'] == 'F' for r in extra)
    rows += extra; images = np.concatenate([images, new])
    andy_cache, andy_rowfile = cache, rowfile
    digest = lambda fields: {hashlib.sha256(im.tobytes()).hexdigest() for im in fields}
    assert len(rows) == len(images) == 3004 and not digest(images) & digest(vimages)
    public_paths = []
    if ce_only:
        prefix = 'public_photo' if public_photos else 'minor_F'
        cache, rowfile = WORK / (prefix + '_inputs.npz'), WORK / (prefix + '_rows.json')
        receiptfile, reviewfile = OUT.parent / (prefix + '_freeze.json'), OUT.parent / (prefix + '_review.json')
        receipt = json.loads(receiptfile.read_text()); review = json.loads(reviewfile.read_text())
        assert review['admitted_for_training'] and review['input_sha256'] == receipt['input_sha256'] == sha256(cache)
        assert receipt['rows_sha256'] == sha256(rowfile)
        extra = json.loads(rowfile.read_text())
        with np.load(cache, allow_pickle=False) as z: new = z['images']
        assert len(extra) == len(new) == receipt['fields']
        assert not digest(new) & digest(vimages)
        admitted = review.get('admitted_indices', list(range(len(extra))))
        assert len(set(admitted)) == len(admitted) and all(0 <= i < len(extra) for i in admitted)
        existing = digest(images); keep = [i for i in admitted if hashlib.sha256(new[i].tobytes()).hexdigest() not in existing]
        rows += [extra[i] for i in keep]; images = np.concatenate([images, new[keep]])
        public_paths = [cache, rowfile, receiptfile, reviewfile]
    source = json.loads((OUT.parent / 'licensed_expanded_sources.json').read_text())
    yb = json.loads((OUT.parent / 'yb_series_sources.json').read_text())[0]['channel_id']
    actors = [source['jared14']['channel_id'], yb]
    target = np.array([LABELS.index(r['chord']) for r in rows]); person = np.array([r['instructor_id'] for r in rows])
    w = weights(rows).astype(float); groups = [np.flatnonzero(target == c) for c in range(10)]
    anchor = {(p, c): np.flatnonzero((person == p) & (target == c)) for p in actors for c in range(9)}
    assert all(len(g) for g in anchor.values()) and all(len(set(person[g])) >= 2 for g in groups[:9])
    parent = OUT.parent / 'convnext_aligned/selected.pt'
    assert sha256(parent) == json.loads((parent.parent / 'freeze.json').read_text())['selected_sha256']
    model = network(); checkpoint = torch.load(parent, map_location='cpu', weights_only=True)
    assert tuple(checkpoint['metadata']['labels']) == LABELS
    model.load_state_dict(checkpoint['state_dict'], strict=True); del checkpoint
    frozen = 4 if public_photos else 6
    for p in model.features[:frozen].parameters(): p.requires_grad_(False)
    model.to(device)
    optimizer = torch.optim.AdamW([{'params': model.features[frozen:].parameters(), 'lr': 3e-5 if ce_only else 7.5e-5},
        {'params': model.classifier.parameters(), 'lr': 1e-4 if ce_only else 3e-4}], weight_decay=.01)
    paths = [WORK / 'native_inputs.npz', WORK / 'yb_inputs.npz', WORK / 'yb_rows.json', andy_cache, andy_rowfile, parent,
        OUT.parent / 'yb_input_review.json', OUT.parent / 'andy_F_review.json', Path('nine_goal_spatial.py'), Path('nine_goal_native.py')] + public_paths
    steps = math.ceil(len(rows) / 20); rng = np.random.default_rng(581)
    epochs = 8 if ce_only else 10
    save(OUT / 'declaration.json', {'architecture': 'convnext_tiny.linear10', 'labels': LABELS, 'epochs': epochs, 'seed': 581,
        'objective': 'CE(label_smoothing=.05)' if ce_only else 'CE(label_smoothing=.05) +.1 supervised contrastive loss, temperature.1; unknown has no contrastive positives',
        'sampler': 'Exactly two weighted examples per output class per batch' if ce_only else 'Each batch:one example per target chord from one complete performer, cross-performer same-chord pairs, plus two unknowns',
        'anchor_people': [] if ce_only else actors, 'batch_size': 20, 'examples_per_class_per_epoch': 2 * steps,
        'frozen_features': f'features0..{frozen-1}; train features{frozen}..7 and existing classifier only; no runtime architecture change',
        'backbone_lr': 3e-5 if ce_only else 7.5e-5, 'head_lr': 1e-4 if ce_only else 3e-4,
        'training_class_counts': dict(Counter(r['chord'] for r in rows)), 'training_fields': len(rows),
        'development_holds': 27, 'development_status': 'Previously exposed three performers, never fitting examples; not an independent final test',
        'code_sha256': sha256(__file__), 'input_files': {str(p): sha256(p) for p in paths}, 'prediction_input': 'RGB3 only, no audio or person identity',
        'selection': 'Maximum balanced development accuracy, then lower cross entropy', 'preprocessing': 'native_hand_field_v1 with original-field fallback'})
    history = []; best = (-1., -float('inf')); started = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train(); model.features[:frozen].eval(); total = ce_total = con_total = 0.; seen = Counter()
        for _ in range(steps):
            actor = actors[int(rng.integers(2))]; index = []
            for c in range(9):
                if ce_only:
                    index.extend(rng.choice(groups[c], 2, replace=True, p=w[groups[c]] / w[groups[c]].sum()).tolist())
                else:
                    a = int(rng.choice(anchor[actor, c])); pool = groups[c][person[groups[c]] != actor]
                    b = int(rng.choice(pool, p=w[pool] / w[pool].sum())); index.extend([a, b])
                    assert person[a] != person[b]
            index.extend(rng.choice(groups[9], 2, replace=True, p=w[groups[9]] / w[groups[9]].sum()).tolist())
            index = rng.permutation(index); seen.update(int(target[i]) for i in index); batch = []
            for i in index:
                im, _ = affine_view(images[i], rng.uniform(-12, 12), rng.uniform(.85, 1), rng.uniform(-1, 1, 2))
                im = ((im.astype(np.float32) - 128) * rng.uniform(.8, 1.2) + 128 + rng.uniform(-15, 15)).clip(0, 255).astype(np.uint8)
                if rng.random() < .2: im = np.repeat(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)
                if rng.random() < .5: im = im[:, ::-1].copy()
                batch.append(im)
            x = torch.from_numpy(normalized(np.stack(batch))).to(device); y = torch.from_numpy(target[index]).long().to(device)
            optimizer.zero_grad(set_to_none=True)
            embedding = model.classifier[:-1](model.avgpool(model.features(x))); logits = model.classifier[-1](embedding)
            ce = torch.nn.functional.cross_entropy(logits, y, label_smoothing=.05)
            con = embedding.sum() * 0 if ce_only else contrastive_loss(embedding, y); loss = ce + .1 * con
            if not torch.isfinite(loss): raise ValueError('Nonfinite cross-performer loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
            total += loss.item(); ce_total += ce.item(); con_total += con.item()
        assert seen == Counter({i: 2 * steps for i in range(10)})
        model.eval(); p = probabilities(model, vimages, device); metric, predictions = score(validation, p)
        ce_val = float(-np.log(p[np.arange(len(validation)), [LABELS.index(r['chord']) for r in validation]].clip(1e-8)).mean())
        key = (metric['holds']['balanced_accuracy'], -ce_val)
        if key > best:
            best = key
            torch.save({'metadata': {'architecture': 'convnext_tiny.linear10', 'labels': LABELS, 'epoch': epoch, 'preprocessing': 'native_hand_field_v1'}, 'state_dict': cpu_state(model)}, OUT / 'selected.pt')
            save(OUT / 'selected_validation.json', {'epoch': epoch, 'metrics': metric, 'predictions': predictions})
        history.append({'epoch': epoch, 'loss': total / steps, 'ce': ce_total / steps, 'contrastive': con_total / steps,
            'development_correct': metric['holds']['correct'], 'development_total': 27, 'cross_entropy': ce_val, 'seconds': time.monotonic()-started})
        save(OUT / 'history.json', history); print(history[-1], flush=True)
    save(OUT / 'freeze.json', {'selected_sha256': sha256(OUT / 'selected.pt'), 'seconds': time.monotonic()-started, 'final_test_opened': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--public-photos', action='store_true'); mode.add_argument('--minor-f', action='store_true')
    args = parser.parse_args(); main(args.public_photos, args.minor_f)
