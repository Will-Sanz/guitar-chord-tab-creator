"""Fine finger/string-position classifier with a small spatial ConvNeXt head."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time
import cv2
import numpy as np
import torch
import torchvision
from torchvision.models import convnext_tiny
from balanced_nine import score, selfcheck
from chord_geometry import affine_view
from joint_graph_experiment import weights
from nine_chord_followup import LABELS, probabilities
from nine_goal_train import data, WORK
from supervised_model import normalized, sha256
from supervised_train import cpu_state
from train_basic_chords import save

OUT = Path('results/nine_goal_2026_11_11/spatial')


def network():
    model = convnext_tiny(weights=None)
    model.features = model.features[:4]
    model.avgpool = torch.nn.Identity()
    model.classifier = torch.nn.Sequential(torch.nn.Conv2d(192, 32, 1), torch.nn.GELU(), torch.nn.Flatten(),
        torch.nn.LayerNorm(32 * 28 * 28), torch.nn.Dropout(.35), torch.nn.Linear(32 * 28 * 28, 10))
    return model


def dataset():
    rows, unused, validation, unused_validation = data(); del unused, unused_validation
    rows += json.loads((WORK / 'licensed_expanded_rows.json').read_text())
    native = WORK / 'native_inputs.npz'; audit = json.loads((OUT.parent / 'native_inputs.json').read_text())
    assert sha256(native) == audit['cache_sha256']
    with np.load(native, allow_pickle=False) as z:
        count = int(z['training_fields']); fields = z['images']
    assert count == len(rows) == 2914
    # Replace the old F-only seed with the same person's complete, balanced nine-chord cohort.
    keep = [i for i, r in enumerate(rows) if r.get('corpus') != 'ybF']; assert len(rows) - len(keep) == 10
    review = json.loads((OUT.parent / 'yb_input_review.json').read_text()); freeze = json.loads((OUT.parent / 'yb_input_freeze.json').read_text())
    assert review['admitted'] and review['input_sha256'] == freeze['cache_sha256'] == sha256(WORK / 'yb_inputs.npz')
    assert sha256(WORK / 'yb_rows.json') == freeze['rows_sha256']
    extra = json.loads((WORK / 'yb_rows.json').read_text())
    with np.load(WORK / 'yb_inputs.npz', allow_pickle=False) as z: new = z['images']
    assert len(extra) == len(new) == 90 and Counter(r['chord'] for r in extra) == Counter({c: 10 for c in LABELS[:-1]})
    images = np.concatenate([fields[keep], new]); vimages = fields[count:].copy(); rows = [rows[i] for i in keep] + extra
    digest = lambda x: {hashlib.sha256(im.tobytes()).hexdigest() for im in x}
    assert not digest(images) & digest(vimages) and len(images) == len(rows) == 2994 and len(vimages) == len(validation) == 135
    return rows, images, validation, vimages


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / 'history.json').exists(): raise FileExistsError('Preserve spatial-model experiment')
    selfcheck(); torch.set_num_threads(2); cv2.setNumThreads(2); torch.manual_seed(581)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    if device.type != 'mps': raise RuntimeError('Use local GPU for this fit')
    rows, images, validation, vimages = dataset(); model = network()
    parent = OUT.parent / 'convnext_aligned/selected.pt'; parent_freeze = json.loads((parent.parent / 'freeze.json').read_text())
    assert sha256(parent) == parent_freeze['selected_sha256']
    checkpoint = torch.load(parent, map_location='cpu', weights_only=True); assert tuple(checkpoint['metadata']['labels']) == LABELS
    allowed = model.state_dict(); state = {k: v for k, v in checkpoint['state_dict'].items() if k.startswith('features.') and k in allowed}
    missing = model.load_state_dict(state, strict=False)
    assert not missing.unexpected_keys and all(k.startswith('classifier.') for k in missing.missing_keys)
    del checkpoint, state, allowed
    model.to(device)
    for parameter in model.features.parameters(): parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW([{'params': model.features.parameters(), 'lr': 3e-5}, {'params': model.classifier.parameters(), 'lr': 3e-4}], weight_decay=.01)
    targets = np.array([LABELS.index(r['chord']) for r in rows]); w = weights(rows).astype(float)
    groups = [np.flatnonzero(targets == i) for i in range(10)]; sampling = [w[g] / w[g].sum() for g in groups]
    steps = math.ceil(len(rows) / 10); rng = np.random.default_rng(581); history = []; best = (-1., -float('inf'))
    paths = [WORK / 'native_inputs.npz', WORK / 'yb_inputs.npz', WORK / 'yb_rows.json', OUT.parent / 'yb_input_review.json', parent]
    save(OUT / 'declaration.json', {'architecture': 'convnext_tiny.prefix4.spatial32x28x28.linear10', 'labels': LABELS,
        'epochs': 12, 'head_only_epochs': 2, 'seed': 581, 'batch': 'Exactly one weighted sample per output class, ten images per batch',
        'samples_per_class_per_epoch': steps, 'native_training_counts': dict(Counter(r['chord'] for r in rows)),
        'validation': 'Same exposed27holds/135frames, three per target chord; no independent final test',
        'preprocessing': 'Native-resolution canonical hand where available, original-field fallback; older training fields retain cached resolution',
        'augmentation': 'Rotation+-8deg, shrink.9..1, bounded translation, horizontal flip.5, grayscale.3, contrast/brightness jitter',
        'backbone_lr': 3e-5, 'head_lr': 3e-4, 'weight_decay': .01, 'label_smoothing': .05,
        'selection': 'Maximum balanced development accuracy, then lower frame cross entropy',
        'parameters': sum(p.numel() for p in model.parameters()), 'torch_version': str(torch.__version__), 'torchvision_version': torchvision.__version__,
        'code_sha256': sha256(__file__), 'input_files': {str(p): sha256(p) for p in paths}, 'prediction_vision_only': True})
    started = time.monotonic()
    for epoch in range(1, 13):
        model.train()
        if epoch <= 2: model.features.eval()
        if epoch == 3:
            for parameter in model.features.parameters(): parameter.requires_grad_(True)
        total = 0.; seen = Counter()
        for _ in range(steps):
            index = [int(rng.choice(groups[c], p=sampling[c])) for c in rng.permutation(10)]; batch = []
            seen.update(int(targets[i]) for i in index)
            for i in index:
                im, _ = affine_view(images[i], rng.uniform(-8, 8), rng.uniform(.9, 1), rng.uniform(-1, 1, 2))
                im = ((im.astype(np.float32) - 128) * rng.uniform(.8, 1.2) + 128 + rng.uniform(-15, 15)).clip(0, 255).astype(np.uint8)
                if rng.random() < .3: im = np.repeat(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)
                if rng.random() < .5: im = im[:, ::-1].copy()
                batch.append(im)
            x = torch.from_numpy(normalized(np.stack(batch))).to(device); y = torch.from_numpy(targets[index]).long().to(device)
            optimizer.zero_grad(set_to_none=True); loss = torch.nn.functional.cross_entropy(model(x), y, label_smoothing=.05)
            if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step(); total += loss.item()
        assert seen == Counter({i: steps for i in range(10)})
        model.eval(); p = probabilities(model, vimages, device); metric, predictions = score(validation, p)
        ce = float(-np.log(p[np.arange(len(validation)), [LABELS.index(r['chord']) for r in validation]].clip(1e-8)).mean())
        key = (metric['holds']['balanced_accuracy'], -ce)
        if key > best:
            best = key
            torch.save({'metadata': {'architecture': 'convnext_tiny.prefix4.spatial32x28x28.linear10', 'labels': LABELS, 'epoch': epoch, 'preprocessing': 'native_hand_field_v1'}, 'state_dict': cpu_state(model)}, OUT / 'selected.pt')
            save(OUT / 'selected_validation.json', {'epoch': epoch, 'metrics': metric, 'predictions': predictions})
        history.append({'epoch': epoch, 'loss': total / steps, 'development_correct': metric['holds']['correct'], 'development_total': 27, 'cross_entropy': ce, 'seconds': time.monotonic()-started})
        save(OUT / 'history.json', history); print(history[-1], flush=True)
    restored = network().eval().to(device); restored.load_state_dict(torch.load(OUT / 'selected.pt', map_location='cpu', weights_only=True)['state_dict'], strict=True)
    assert np.isfinite(probabilities(restored, vimages[:8], device)).all()
    save(OUT / 'freeze.json', {'selected_sha256': sha256(OUT / 'selected.pt'), 'seconds': time.monotonic()-started, 'final_test_opened': False})


if __name__ == '__main__': main()
