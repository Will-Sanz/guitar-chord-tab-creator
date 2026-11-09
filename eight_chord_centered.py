"""Consistent hand-centered image training/inference; historical experiments stay frozen."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import eight_chord_neural as neural
from chord_geometry import affine_view
from supervised_model import prepare_rgb, normalized, sha256
from train_basic_chords import save

ROOT = Path('results/eight_chord_centered_2026_11_09')
WORK = Path('scratch/eight_chord_centered_20261109')
PROTOCOL = Path('results/basic_chords_2026_11_09/PROTOCOL_CENTERED.md')
PARENT = Path('scratch/eight_chord_teachers_20261109')


def center_rgb(rgb, detector):
    if rgb.shape != (224, 224, 3) or rgb.dtype != np.uint8:
        raise ValueError('Expected prepared224px RGB field')
    box = detector.detect(rgb)
    if box is None:
        return rgb, False, None
    box = np.asarray(box, float)
    if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
        raise ValueError('Invalid detected hand box')
    center = (box[:2] + box[2:]) / 2; side = np.max(box[2:] - box[:2]) * 1.8
    x0, y0 = np.maximum(0, np.floor(center - side / 2)).astype(int)
    x1, y1 = np.minimum(224, np.ceil(center + side / 2)).astype(int)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return rgb, False, None
    return prepare_rgb(rgb[y0:y1, x0:x1, ::-1].copy()), True, [int(x0), int(y0), int(x1), int(y1)]


def prepare():
    from guifir_pose import JointEstimator
    from joint_graph_experiment import assets_check
    from eight_chord_teachers import verify_inputs
    if WORK.exists():
        raise FileExistsError('Preserve centered preparation')
    verify_inputs(); assets_check(); detector = JointEstimator()
    rows = json.loads((PARENT / 'rows.json').read_text())
    with np.load(PARENT / 'inputs.npz', allow_pickle=False) as z:
        original = z['images']
    images, available, decisions = [], [], []
    for i, image in enumerate(original):
        centered, ok, box = center_rgb(image, detector); images.append(centered); available.append(ok)
        decisions.append({'frame_id': rows[i]['frame_id'], 'available': ok, 'box': box,
             'input_sha256': hashlib.sha256(centered.tobytes()).hexdigest()})
        if i % 400 == 0:
            print('centered fields', i, '/', len(rows), flush=True)
    reserved = {decisions[i]['input_sha256'] for i, row in enumerate(rows) if row['split'] != 'train'}
    seen, train, duplicates = {}, [], 0
    for i, row in enumerate(rows):
        if row['split'] != 'train' or (not available[i] and row['chord'] != 'unknown'):
            continue
        digest = decisions[i]['input_sha256']
        if digest in seen and seen[digest] != row['chord']:
            raise ValueError('Conflicting identical centered training fields')
        if digest in reserved or digest in seen:
            duplicates += 1; continue
        seen[digest] = row['chord']; train.append(i)
    WORK.mkdir(); ROOT.mkdir(exist_ok=True)
    np.savez_compressed(WORK / 'inputs.npz', images=np.stack(images), available=np.array(available), train=np.array(train))
    save(WORK / 'rows.json', rows); save(WORK / 'crop_decisions.json', decisions)
    save(ROOT / 'data_audit.json', {'inputs_sha256': sha256(WORK / 'inputs.npz'), 'rows_sha256': sha256(WORK / 'rows.json'),
         'crop_decisions_sha256': sha256(WORK / 'crop_decisions.json'), 'native_training_fields': len(train),
         'training_counts': dict(Counter(rows[i]['chord'] for i in train)), 'exact_duplicates_removed': duplicates,
         'missing_hand_training_counts': dict(Counter(r['chord'] for r, ok in zip(rows, available) if r['split'] == 'train' and not ok)),
         'missing_hand_evaluation_counts': {s: dict(Counter(r['chord'] for r, ok in zip(rows, available) if r['split'] == s and not ok)) for s in ('development', 'new_pilot')},
         'evaluation_frames_never_removed': True, 'parent_data_audit_sha256': sha256('results/eight_chord_teachers_2026_11_09/data_audit.json')})


def inputs():
    audit = json.loads((ROOT / 'data_audit.json').read_text())
    for name, key in [('inputs.npz', 'inputs_sha256'), ('rows.json', 'rows_sha256')]:
        if sha256(WORK / name) != audit[key]:
            raise ValueError('Centered inputs changed')
    rows = json.loads((WORK / 'rows.json').read_text())
    with np.load(WORK / 'inputs.npz', allow_pickle=False) as z:
        return rows, z['images'], z['available'], z['train']


def train():
    import torch
    from joint_graph_experiment import weights
    path = ROOT / 'finetuned.pt'
    if path.exists():
        raise FileExistsError('Preserve model8')
    rows, images, _, ids = inputs(); images = images[ids]; rr = [rows[i] for i in ids]
    torch.manual_seed(581); torch.set_num_threads(4); torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    w = weights(rr).astype(np.float32); target = np.array([neural.LABELS.index(r['chord']) for r in rr])
    parent = Path('results/eight_chord_teachers_2026_11_09/finetuned.pt')
    assert sha256(parent) == json.loads((parent.parent / 'artifacts.json').read_text())['checkpoints'][parent.name]
    model, metadata = neural.load_checkpoint(parent); model.to(device); model.eval()
    optimizer = torch.optim.AdamW([{'params': model.classifier.parameters(), 'lr': .0001},
                                  {'params': model.features.parameters(), 'lr': .00003}], weight_decay=.001)
    rng = np.random.default_rng(581); losses = []; started = time.perf_counter()
    for epoch in range(1, 7):
        pairs = [(i, view) for i in range(len(images)) for view in range(3)]; order = rng.permutation(len(pairs)); total = 0.
        for start in range(0, len(order), 32):
            selected = [pairs[k] for k in order[start:start + 32]]; batch = []
            for i, view in selected:
                image = images[i]
                if view:
                    image, _ = affine_view(image, rng.uniform(-8, 8), rng.uniform(.92, 1.), rng.uniform(-1, 1, 2))
                    image = (image.astype(np.float32) * rng.uniform(.85, 1.15)).clip(0, 255).astype(np.uint8)
                if view == 2:
                    image = image[:, ::-1].copy()
                batch.append(image)
            index = [i for i, _ in selected]; x = torch.from_numpy(normalized(np.stack(batch))).to(device)
            y = torch.from_numpy(target[index]).long().to(device); weight = torch.from_numpy(w[index]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = (torch.nn.functional.cross_entropy(model(x), y, reduction='none') * weight).sum() / len(index)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite centered training loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
            total += float(loss.detach().cpu()) * len(index)
        losses.append(total / len(pairs)); print('model8 epoch', epoch, 'loss', losses[-1], 'elapsed', round(time.perf_counter() - started), flush=True)
    metadata = {**metadata, 'model_iteration': 8, 'epochs': 6, 'native_training_fields': len(ids), 'training_views': len(ids) * 3,
         'parent_sha256': sha256(parent), 'data_audit_sha256': sha256(ROOT / 'data_audit.json'), 'protocol_sha256': sha256(PROTOCOL),
         'centering': 'frozen_detector_square1.8_clipped_preparedRGB224_v1', 'horizontal_reflection_view': True}
    torch.save({'metadata': metadata, 'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}, path)
    neural.load_checkpoint(path)
    save(ROOT / 'artifacts.json', {'checkpoints': {path.name: sha256(path)}, 'code_sha256': sha256(__file__), 'seconds': time.perf_counter() - started})
    save(ROOT / 'losses.json', losses)


class Predictor(neural.Predictor):
    def __init__(self, path=ROOT / 'finetuned.pt'):
        from guifir_pose import JointEstimator
        from joint_graph_experiment import assets_check
        super().__init__(path); assets_check(); self.detector = JointEstimator()
        _, meta = neural.load_checkpoint(path)
        if meta.get('centering') != 'frozen_detector_square1.8_clipped_preparedRGB224_v1':
            raise ValueError('Expected the hand-centered model')
        self.metadata['name'] = 'Eight basic chords / consistent hand-centered MobileNetV2'

    def predict_bgr(self, crop):
        import torch
        image, ok, _ = center_rgb(prepare_rgb(crop), self.detector)
        if not ok:
            return 'unknown', 1.
        with torch.inference_mode():
            p = self.model(torch.from_numpy(normalized(image[None]))).softmax(1)[0].numpy()
        return (neural.LABELS[int(p.argmax())] if p.max() >= .4 else 'unknown'), float(p.max())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('command', choices=('prepare', 'train'))
    args = parser.parse_args(); {'prepare': prepare, 'train': train}[args.command]()
