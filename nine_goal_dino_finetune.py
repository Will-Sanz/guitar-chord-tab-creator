"""Fine-tune the cached transformer on reviewed RGB fields, with balanced batches."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from balanced_nine import score, selfcheck
from chord_geometry import affine_view
from joint_graph_experiment import weights
from nine_chord_followup import LABELS, probabilities
from nine_goal_spatial import dataset
from nine_goal_train import WORK
from supervised_model import normalized, sha256
from supervised_train import cpu_state
from train_basic_chords import save
from transformer_chords import load_encoder, ASSETS, WEIGHTS_SHA, REVISION

OUT = Path('results/nine_goal_2026_11_11/dino_finetuned')


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = load_encoder(ASSETS)
        self.classifier = torch.nn.Sequential(torch.nn.LayerNorm(768), torch.nn.Dropout(.1), torch.nn.Linear(768, 10))

    def forward(self, x):
        output = self.encoder.forward_features(x)
        features = torch.cat([output['x_norm_clstoken'], output['x_norm_patchtokens'].mean(1)], 1)
        return self.classifier(features)


def data():
    rows, images, validation, vimages = dataset(); blocks = [images]; paths = []
    for prefix, input_key, admitted in [('andy_F', 'inputs_sha256', 'admitted'),
            ('public_photo', 'input_sha256', 'admitted_for_training'), ('minor_F', 'input_sha256', 'admitted_for_training')]:
        root = OUT.parent; cache = WORK / (prefix + '_inputs.npz'); rowfile = WORK / (prefix + '_rows.json')
        receiptfile = root / (prefix + '_freeze.json'); reviewfile = root / (prefix + '_review.json')
        receipt = json.loads(receiptfile.read_text()); review = json.loads(reviewfile.read_text())
        assert review[admitted] and receipt[input_key] == sha256(cache)
        assert review.get('input_sha256', review.get('inputs_sha256')) == sha256(cache)
        assert receipt['rows_sha256'] == sha256(rowfile)
        extra = json.loads(rowfile.read_text())
        with np.load(cache, allow_pickle=False) as z: fields = z['images']
        assert len(extra) == len(fields)
        keep = review.get('admitted_indices', list(range(len(extra))))
        assert len(set(keep)) == len(keep) and all(0 <= i < len(extra) for i in keep)
        rows += [extra[i] for i in keep]; blocks.append(fields[keep]); paths += [cache, rowfile, receiptfile, reviewfile]
    images = np.concatenate(blocks)
    digest = lambda fields: {hashlib.sha256(im.tobytes()).hexdigest() for im in fields}
    assert len(rows) == len(images) == 4606 and len(validation) == len(vimages) == 135
    assert not digest(images) & digest(vimages)
    return rows, images, validation, vimages, paths


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / 'declaration.json').exists(): raise FileExistsError('Preserve first transformer fine-tune')
    selfcheck(); torch.manual_seed(581); cv2.setNumThreads(1)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    if device.type != 'mps': raise RuntimeError('Use local GPU for this fit')
    rows, images, validation, vimages, paths = data(); model = Model().to(device); torch.set_num_threads(2)
    backbone = list(model.encoder.blocks[-4:].parameters()) + list(model.encoder.norm.parameters())
    optimizer = torch.optim.AdamW([{'params': backbone, 'lr': 1e-5}, {'params': model.classifier.parameters(), 'lr': 3e-4}], weight_decay=.01)
    targets = np.array([LABELS.index(r['chord']) for r in rows]); w = weights(rows).astype(float)
    groups = [np.flatnonzero(targets == c) for c in range(10)]; sampling = [w[g] / w[g].sum() for g in groups]
    rng = np.random.default_rng(581); steps = math.ceil(len(rows) / 10)
    save(OUT / 'declaration.json', {'architecture': 'dinov2_vits14.cls_patchmean.linear10', 'labels': LABELS,
        'epochs': 10, 'head_only_epochs': 2, 'trainable_encoder': 'Last4transformerblocks plus outputLayerNorm after epoch2',
        'backbone_lr': 1e-5, 'head_lr': 3e-4, 'weight_decay': .01, 'label_smoothing': .05, 'seed': 581,
        'batch': 'Exactly one weighted example per output class', 'samples_per_class_per_epoch': steps,
        'training_fields': len(rows), 'class_counts': dict(Counter(r['chord'] for r in rows)),
        'development': 'Same exposed27holds/135frames,3holds/chord; not an independent final test',
        'preprocessing': 'Native hand normalization where available; original-field fallback; RGB3 only',
        'augmentation': 'rotation+-12deg,scale.85..1,boundedtranslation,brightness/contrast,grayscale.2,horizontalflip.5',
        'selection': 'Maximum balanced development accuracy, then lower frame cross entropy',
        'code_sha256': sha256(__file__), 'encoder_revision': REVISION, 'encoder_weights_sha256': WEIGHTS_SHA,
        'input_files': {str(p): sha256(p) for p in paths + [Path('nine_goal_spatial.py'), Path('nine_goal_native.py')]},
        'final_test_opened': False, 'paid_compute': False})
    history = []; best = (-1., -float('inf')); started = time.monotonic()
    for epoch in range(1, 11):
        if epoch == 3:
            for parameter in backbone: parameter.requires_grad_(True)
        model.train(); model.encoder.eval()
        if epoch >= 3: model.encoder.blocks[-4:].train()
        total = 0.; seen = Counter()
        for step in range(steps):
            index = [int(rng.choice(groups[c], p=sampling[c])) for c in rng.permutation(10)]; batch = []
            seen.update(int(targets[i]) for i in index)
            for i in index:
                im, _ = affine_view(images[i], rng.uniform(-12, 12), rng.uniform(.85, 1), rng.uniform(-1, 1, 2))
                im = ((im.astype(np.float32) - 128) * rng.uniform(.8, 1.2) + 128 + rng.uniform(-15, 15)).clip(0, 255).astype(np.uint8)
                if rng.random() < .2: im = np.repeat(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)[..., None], 3, 2)
                if rng.random() < .5: im = im[:, ::-1].copy()
                batch.append(im)
            x = torch.from_numpy(normalized(np.stack(batch))).to(device); y = torch.from_numpy(targets[index]).long().to(device)
            optimizer.zero_grad(set_to_none=True); logits = model(x)
            assert logits.shape == (10, 10)
            loss = torch.nn.functional.cross_entropy(logits, y, label_smoothing=.05)
            if not torch.isfinite(loss): raise ValueError('Nonfinite fine-tuning loss')
            loss.backward()
            if step == 0:
                assert model.classifier[-1].weight.grad is not None
                assert model.encoder.patch_embed.proj.weight.grad is None
                assert (backbone[0].grad is not None) == (epoch >= 3)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step(); total += loss.item()
        assert seen == Counter({c: steps for c in range(10)})
        model.eval(); p = probabilities(model, vimages, device); metrics, ledger = score(validation, p)
        ce = float(-np.log(p[np.arange(len(validation)), [LABELS.index(r['chord']) for r in validation]].clip(1e-8)).mean())
        key = (metrics['holds']['balanced_accuracy'], -ce)
        if key > best:
            best = key
            torch.save({'metadata': {'architecture': 'dinov2_vits14.cls_patchmean.linear10', 'labels': LABELS, 'epoch': epoch}, 'state_dict': cpu_state(model)}, OUT / 'selected.pt')
            save(OUT / 'selected_validation.json', {'epoch': epoch, 'metrics': metrics, 'predictions': ledger})
        history.append({'epoch': epoch, 'loss': total / steps, 'development_correct': metrics['holds']['correct'],
            'development_total': 27, 'cross_entropy': ce, 'seconds': time.monotonic() - started})
        save(OUT / 'history.json', history); print(history[-1], flush=True)
    model.load_state_dict(torch.load(OUT / 'selected.pt', map_location='cpu', weights_only=True)['state_dict'], strict=True)
    model.eval(); assert np.isfinite(probabilities(model, vimages[:8], device)).all()
    save(OUT / 'freeze.json', {'selected_sha256': sha256(OUT / 'selected.pt'), 'seconds': time.monotonic() - started,
        'strict_checkpoint_reload': True, 'final_test_opened': False})


if __name__ == '__main__': main()
