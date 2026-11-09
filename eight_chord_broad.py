"""Broader hand-centered data and full-network fine-tuning after documented transfer failure."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
import eight_chord_neural as neural
from chord_geometry import affine_view
from guifir_pose import JointEstimator
from supervised_model import prepare_rgb, normalized, sha256
from train_basic_chords import save

WORK = Path('scratch/eight_chord_broad_20261109')
ROOT = Path('results/eight_chord_broad_2026_11_09')
OLD = Path('scratch/eight_chord_neural_20261109')


def prepare():
    if (WORK / 'inputs.npz').exists():
        raise FileExistsError('Preserve the broad preparation')
    rows = json.loads((OLD / 'rows.json').read_text())
    ids = [i for i, row in enumerate(rows) if row['corpus'] != 'huggingface']
    with np.load(OLD / 'inputs.npz', allow_pickle=False) as z:
        images = list(z['images'][ids])
    kept = [rows[i] for i in ids]
    manifest = json.loads(Path('scratch/eight_chord_photos_20261109/manifest.json').read_text())
    detector = JointEstimator(); removed = Counter(); private = []
    for i, row in enumerate(manifest):
        if sha256(row['path']) != row['sha256']:
            raise ValueError('Broad source image changed')
        bgr = cv2.imread(row['path'])
        if bgr is None:
            raise ValueError('Broad source image is not decodable')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        box = detector.detect(rgb)
        if box is None:
            removed[row['chord']] += 1
            private.append({**row, 'excluded': 'No detected hand in training source'})
            continue
        x0, y0, x1, y1 = box
        side = max(x1 - x0, y1 - y0) * 1.8; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        crop = (max(0, int(cx - side / 2)), max(0, int(cy - side / 2)), min(bgr.shape[1], int(cx + side / 2)), min(bgr.shape[0], int(cy + side / 2)))
        a, b, c, d = crop
        image = prepare_rgb(bgr[b:d, a:c])
        record = {**row, 'crop': crop, 'split': 'train', 'corpus': 'huggingface', 'instructor_id': 'hf_unresolved',
                  'group': row['source_group'], 'hold_id': row['source_group'], 'frame_id': f'broad_hf_{i}'}
        private.append({**record, 'input_sha256': hashlib.sha256(image.tobytes()).hexdigest()})
        kept.append(record); images.append(image)
    blocked = {hashlib.sha256(im.tobytes()).hexdigest() for row, im in zip(kept, images) if row['split'] != 'train'}
    seen, ids, duplicates = {}, [], 0
    for i, (row, image) in enumerate(zip(kept, images)):
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        if row['split'] == 'train' and (digest in blocked or digest in seen):
            if digest in seen and seen[digest] != row['chord']:
                raise ValueError('Contradictory identical broad training fields')
            duplicates += 1; continue
        if row['split'] == 'train':
            seen[digest] = row['chord']
        ids.append(i)
    WORK.mkdir(parents=True, exist_ok=True)
    output_rows = [kept[i] for i in ids]
    np.savez_compressed(WORK / 'inputs.npz', images=np.stack([images[i] for i in ids]))
    save(WORK / 'rows.json', output_rows); save(WORK / 'photo_review.json', private)
    save(ROOT / 'data_audit.json', {'candidate_photos': len(manifest), 'no_hand_training_exclusions': dict(removed),
        'duplicates_or_evaluation_overlaps_removed': duplicates,
        'counts': {s: dict(Counter(r['chord'] for r in output_rows if r['split'] == s)) for s in ('train', 'development')},
        'accepted_new_photos': dict(Counter(r['chord'] for r in output_rows if r['corpus'] == 'huggingface')),
        'inputs_sha256': sha256(WORK / 'inputs.npz'), 'rows_sha256': sha256(WORK / 'rows.json'),
        'private_photo_review_sha256': sha256(WORK / 'photo_review.json'),
        'parent_data_sha256': sha256(OLD / 'audit.json'), 'source_manifest_sha256': sha256('scratch/eight_chord_photos_20261109/manifest.json'),
        'limits': 'Inherited labels and unknown public identities; detection/crop selection affects training only. Every evaluation example retained. Broader inputs are not independent players.'})
    print(json.dumps(json.loads((ROOT / 'data_audit.json').read_text()), indent=2), flush=True)


def train():
    import torch
    from joint_graph_experiment import weights
    if (ROOT / 'finetuned.pt').exists():
        raise FileExistsError('Preserve model5')
    torch.manual_seed(581); torch.set_num_threads(4); torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    audit = json.loads((ROOT / 'data_audit.json').read_text())
    if sha256(WORK / 'inputs.npz') != audit['inputs_sha256'] or sha256(WORK / 'rows.json') != audit['rows_sha256']:
        raise ValueError('Broad training data changed')
    rows = json.loads((WORK / 'rows.json').read_text()); ids = [i for i, r in enumerate(rows) if r['split'] == 'train']
    with np.load(WORK / 'inputs.npz', allow_pickle=False) as z:
        images = z['images'][ids]
    train_rows = [rows[i] for i in ids]
    weight = weights(train_rows).astype(np.float32)
    target = np.array([neural.LABELS.index(r['chord']) for r in train_rows])
    parent = Path('results/eight_chord_neural_2026_11_09/finetuned.pt')
    parent_receipt = json.loads((parent.parent / 'artifacts.json').read_text())
    if sha256(parent) != parent_receipt['checkpoints'][parent.name]:
        raise ValueError('Parent neural checkpoint changed')
    model, metadata = neural.load_checkpoint(parent); model.to(device); model.eval()
    for p in model.parameters():
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW([{'params': model.classifier.parameters(), 'lr': .0001},
                                  {'params': model.features.parameters(), 'lr': .00003}], weight_decay=.001)
    rng = np.random.default_rng(581); losses = []; started = time.perf_counter()
    for epoch in range(1, 13):
        total = 0.; observations = [(i, view) for i in range(len(images)) for view in range(3)]
        order = rng.permutation(len(observations))
        for start in range(0, len(order), 32):
            pairs = [observations[k] for k in order[start:start + 32]]; batch = []
            for i, view in pairs:
                image = images[i]
                if view:
                    image, _ = affine_view(image, rng.uniform(-8, 8), rng.uniform(.92, 1.), rng.uniform(-1, 1, 2))
                    image = (image.astype(np.float32) * rng.uniform(.85, 1.15)).clip(0, 255).astype(np.uint8)
                batch.append(image)
            index = [i for i, _ in pairs]
            x = torch.from_numpy(normalized(np.stack(batch))).to(device)
            y = torch.from_numpy(target[index]).long().to(device); w = torch.from_numpy(weight[index]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = (torch.nn.functional.cross_entropy(model(x), y, reduction='none') * w).sum() / len(index)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite broad training loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
            total += float(loss.detach().cpu()) * len(index)
        losses.append(total / len(observations)); print('full network', epoch, 'loss', losses[-1], 'elapsed', round(time.perf_counter() - started), flush=True)
    metadata = {**metadata, 'model_iteration': 5, 'epochs': 12, 'native_training_fields': len(ids), 'training_views': len(ids) * 3,
         'all_feature_blocks_trainable': True, 'parent_sha256': sha256(parent), 'device': str(device),
         'data_audit_sha256': sha256(ROOT / 'data_audit.json'), 'protocol_sha256': sha256('results/basic_chords_2026_11_09/PROTOCOL_BROAD.md')}
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({'metadata': metadata, 'state_dict': state}, ROOT / 'finetuned.pt')
    loaded, _ = neural.load_checkpoint(ROOT / 'finetuned.pt')
    assert all(torch.equal(state[k], v) for k, v in loaded.state_dict().items())
    save(ROOT / 'artifacts.json', {'checkpoints': {'finetuned.pt': sha256(ROOT / 'finetuned.pt')},
          'frozen_before_evaluation': True, 'code_sha256': sha256(__file__), 'seconds': time.perf_counter() - started})
    save(ROOT / 'losses.json', losses)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('command', choices=('prepare', 'train'))
    args = parser.parse_args(); ROOT.mkdir(exist_ok=True)
    {'prepare': prepare, 'train': train}[args.command]()
