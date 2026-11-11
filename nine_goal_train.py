"""Stronger nine-chord encoder selected on exposed performers, never a final test."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from torchvision.models import convnext_tiny
from balanced_nine import inputs, score
from chord_geometry import affine_view
from joint_graph_experiment import weights
from nine_chord_followup import LABELS, probabilities
from supervised_model import normalized, prepare_rgb, sha256
from supervised_train import cpu_state
from ta_edge_experiment import nine_rows, training_indices
from train_basic_chords import save

WORK = Path('scratch/nine_goal_20261111')
OUT = Path('results/nine_goal_2026_11_11/convnext')


def network():
    model = convnext_tiny(weights=None)
    model.classifier[2] = torch.nn.Linear(768, len(LABELS))
    return model


def data():
    old = Path('scratch/ta_edges_20261111')
    rows = nine_rows(json.loads((old / 'rows.json').read_text())); ids = training_indices(rows, True)
    with np.load(old / 'inputs.npz', allow_pickle=False) as z:
        images = list(z['images'][ids])
    rows = [rows[i] for i in ids]
    manifest = json.loads((WORK / 'F_manifest.json').read_text())
    for row in manifest['rows']:
        assert sha256(row['path']) == row['sha256']
        image = cv2.imread(row['path'])
        if image is None:
            raise ValueError('Invalid public training image')
        images.append(prepare_rgb(image))
        rows.append({'chord': 'F', 'corpus': 'hf_F', 'instructor_id': 'unresolved_public_person', 'group': row['source_group']})
    validation, vimages = inputs()
    # All three instructors have been exposed in past experiments; selection only.
    train_hash = {hashlib.sha256(im.tobytes()).hexdigest() for im in images}
    assert not train_hash & {hashlib.sha256(im.tobytes()).hexdigest() for im in vimages}
    assert set(r['chord'] for r in validation) == set(LABELS[:-1])
    assert Counter((r['source'], r['chord']) for r in validation) == Counter({(s, c): 5 for s in ('couch', 'fitchett', 'nutrition') for c in LABELS[:-1]})
    return rows, np.stack(images), validation, vimages


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'history.json').exists():
        raise FileExistsError('Preserve recorded experiment; use a new declared run for changes')
    torch.set_num_threads(4); cv2.setNumThreads(2); torch.manual_seed(581)
    rng = np.random.default_rng(581)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    if device.type != 'mps':
        raise RuntimeError('Use local GPU to keep training practical')
    rows, images, vrows, vimages = data()
    model = network()
    state = torch.load(WORK / 'convnext_tiny-983f1562.pth', map_location='cpu', weights_only=True)
    state.pop('classifier.2.weight'); state.pop('classifier.2.bias')
    missing = model.load_state_dict(state, strict=False)
    assert set(missing.missing_keys) == {'classifier.2.weight', 'classifier.2.bias'} and not missing.unexpected_keys
    model.to(device)
    targets = np.array([LABELS.index(r['chord']) for r in rows])
    sampling = weights(rows).astype(float); sampling /= sampling.sum()
    save(OUT / 'declaration.json', {'seed': 581, 'epochs': 24, 'architecture': 'convnext_tiny', 'labels': LABELS,
        'pretrained_sha256': sha256(WORK / 'convnext_tiny-983f1562.pth'), 'code_sha256': sha256(__file__),
        'training_class_counts': dict(Counter(r['chord'] for r in rows)), 'validation_holds': 27,
        'validation_status': 'Previously exposed three performers, development only; not a new blind test',
        'selection': 'maximum balanced 27-hold accuracy, then lower validation cross entropy',
        'schedule': '2 head-only epochs, then 22 full-network epochs; AdamW backbone 3e-5 head 3e-4',
        'data_files': {str(p): sha256(p) for p in [WORK / 'F_manifest.json', Path('scratch/ta_edges_20261111/inputs.npz'), Path('scratch/balanced_nine_20261111/inputs.npz')]}})
    started = time.monotonic(); history = []; best = (-1., -float('inf'))
    optimizer = None
    for epoch in range(1, 25):
        if epoch in (1, 3):
            for p in model.features.parameters(): p.requires_grad_(epoch >= 3)
            optimizer = torch.optim.AdamW([{'params': model.features.parameters(), 'lr': 3e-5}, {'params': model.classifier.parameters(), 'lr': 3e-4}], weight_decay=.01)
        model.train(); total = 0.
        order = rng.choice(len(rows), len(rows), replace=True, p=sampling)
        for start in range(0, len(order), 16):
            index = order[start:start + 16]; batch = []
            for i in index:
                im, _ = affine_view(images[i], rng.uniform(-12, 12), rng.uniform(.85, 1), rng.uniform(-1, 1, 2))
                im = ((im.astype(np.float32) - 128) * rng.uniform(.75, 1.25) + 128 + rng.uniform(-20, 20)).clip(0, 255).astype(np.uint8)
                if rng.random() < .2: im = np.repeat(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)
                if rng.random() < .5: im = im[:, ::-1].copy()
                batch.append(im)
            x = torch.from_numpy(normalized(np.stack(batch))).to(device)
            y = torch.from_numpy(targets[index]).long().to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x), y, label_smoothing=.05)
            if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
            total += loss.item() * len(index)
        model.eval(); p = probabilities(model, vimages, device); metric, predictions = score(vrows, p)
        ce = float(-np.log(p[np.arange(len(vrows)), [LABELS.index(r['chord']) for r in vrows]].clip(1e-8)).mean())
        key = (metric['holds']['balanced_accuracy'], -ce)
        if key > best:
            best = key
            torch.save({'metadata': {'architecture': 'convnext_tiny.linear10', 'labels': LABELS, 'epoch': epoch}, 'state_dict': cpu_state(model)}, OUT / 'selected.pt')
            save(OUT / 'selected_validation.json', {'epoch': epoch, 'metrics': metric, 'predictions': predictions})
        history.append({'epoch': epoch, 'loss': total / len(rows), 'validation_correct': metric['holds']['correct'], 'validation_total': 27, 'validation_ce': ce, 'seconds': time.monotonic() - started})
        save(OUT / 'history.json', history); print(history[-1], flush=True)
    save(OUT / 'freeze.json', {'selected_sha256': sha256(OUT / 'selected.pt'), 'seconds': time.monotonic() - started, 'final_test_opened': False})


if __name__ == '__main__':
    train()
