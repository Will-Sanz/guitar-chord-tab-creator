"""Reviewed teaching-video expansion; preserve earlier fits and their exposed evaluations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
import basic_chords as kernel
import eight_chord_neural as neural
from chord_geometry import affine_view
from predict import crop_roi
from supervised_model import prepare_rgb, normalized, sha256
from train_basic_chords import save

ROOT = Path('results/eight_chord_teachers_2026_11_09')
WORK = Path('scratch/eight_chord_teachers_20261109')
SOURCE = Path('scratch/eight_chord_tutorials_20261109')
PROTOCOL = Path('results/basic_chords_2026_11_09/PROTOCOL_TEACHERS.md')


def windows():
    rows = []
    for chord, start in {'G': 225, 'C': 263, 'D': 300, 'Em': 334, 'E': 377, 'Am': 412, 'A': 470, 'unknown': 542}.items():
        rows.append(dict(chord=chord, start=start, duration=1, video=str(SOURCE / 'gmm.webm'),
             roi=(.52, .55, .93, .91), corpus='owen_gmm', url='https://www.youtube.com/watch?v=7qqA1eGAJok', split='train'))
    lessons = [('G', 'data/online_pilot/videos/justin_G_gEzwpqmt2gc.mp4', 82, (.49, .04, .94, .96), 'gEzwpqmt2gc'),
        ('C', 'data/online_pilot/videos/justin_C_RBYqdBqogo4.mp4', 84, (.49, .04, .94, .96), 'RBYqdBqogo4'),
        ('D', 'data/online_pilot/videos/justin_D_yh6sPqDEZCY.mp4', 120, (.49, .04, .94, .96), 'yh6sPqDEZCY'),
        ('A', str(SOURCE / 'justin_VkkOFLouQDs.mp4'), 178, (.59, .25, .95, .95), 'VkkOFLouQDs'),
        ('E', str(SOURCE / 'justin_8H393ryDkuY.webm'), 178, (.59, .20, .95, .98), '8H393ryDkuY'),
        ('Em', str(SOURCE / 'justin_Hfm4-yOI6oA.mp4'), 73, (.59, .20, .95, .98), 'Hfm4-yOI6oA'),
        ('Am', str(SOURCE / 'justin_kV_EABwevy4.mp4'), 98, (.59, .20, .95, .98), 'kV_EABwevy4'),
        ('Dm', str(SOURCE / 'justin_8mFF8NYVdtI.mp4'), 138, (.54, .30, .85, .85), '8mFF8NYVdtI')]
    for chord, video, start, roi, video_id in lessons:
        rows.append(dict(chord=chord, start=start + 2, duration=1, video=video, roi=roi, corpus='justin_sandercoe',
             url='https://www.youtube.com/watch?v=' + video_id, split='train'))
    for chord, starts in {'E': (200, 201), 'Em': (330, 331), 'Am': (402, 403), 'C': (466, 468),
                          'Dm': (620, 645), 'D': (765, 766), 'G': (913, 914), 'A': (950, 975)}.items():
        for start in starts:
            roi = (.58, .20, .98, .85) if chord in ('E', 'Em', 'Am', 'D', 'A') else ((.40, .18, .76, .88) if chord == 'C' else (.35, .27, .74, .87))
            rows.append(dict(chord=chord, start=start, duration=1, video=str(SOURCE / 'MeAATM_PVAA.webm'),
                 roi=roi, corpus='good_guitarist', url='https://www.youtube.com/watch?v=MeAATM_PVAA', split='new_pilot'))
    return rows


def prepare():
    if WORK.exists():
        raise FileExistsError('Preserve teaching inputs')
    parent = Path('scratch/eight_chord_broad_20261109')
    audit = json.loads(Path('results/eight_chord_broad_2026_11_09/data_audit.json').read_text())
    if sha256(parent / 'inputs.npz') != audit['inputs_sha256'] or sha256(parent / 'rows.json') != audit['rows_sha256']:
        raise ValueError('Parent data changed')
    rows = json.loads((parent / 'rows.json').read_text())
    with np.load(parent / 'inputs.npz', allow_pickle=False) as z:
        images = list(z['images'])
    swift = Path('scratch/eight_chord_instructor_20261109')
    with np.load(swift / 'inputs.npz', allow_pickle=False) as z:
        images.extend(z['images'])
    for r in json.loads((swift / 'rows.json').read_text()):
        rows.append({**r, 'split': 'train', 'corpus': 'swiftlessons', 'instructor_id': 'rob_swift',
                     'group': r['hold_id'], 'frame_id': r['hold_id'] + '_' + str(r['seconds'])})
    sources = {}; decisions = windows()
    for n, window in enumerate(decisions):
        video = window['video']; sources.setdefault(video, sha256(video))
        cap = cv2.VideoCapture(video)
        try:
            for fraction in ((.125, .375, .625, .875) if window['split'] == 'train' else (1/3, 2/3)):
                seconds = window['start'] + window['duration'] * fraction
                cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000); ok, frame = cap.read()
                if not ok:
                    raise ValueError(f'Intended sample not decodable: {video} at {seconds}')
                crop, _ = crop_roi(frame, window['roi']); image = prepare_rgb(crop); images.append(image)
                hold = f'{window["corpus"]}_{window["chord"]}_{n}'
                rows.append({**window, 'seconds': seconds, 'instructor_id': window['corpus'], 'group': hold,
                     'hold_id': hold, 'frame_id': hold + '_' + str(seconds), 'input_sha256': hashlib.sha256(image.tobytes()).hexdigest()})
        finally:
            cap.release()
    assert sum(r['split'] == 'new_pilot' for r in rows) == 32
    reserved = {hashlib.sha256(im.tobytes()).hexdigest() for r, im in zip(rows, images) if r['split'] != 'train'}
    seen, keep, duplicates = {}, [], 0
    for i, (r, im) in enumerate(zip(rows, images)):
        digest = hashlib.sha256(im.tobytes()).hexdigest()
        if r['split'] == 'train':
            if digest in seen and seen[digest] != r['chord']:
                raise ValueError('Contradictory identical teaching inputs')
            if digest in reserved or digest in seen:
                duplicates += 1; continue
            seen[digest] = r['chord']
        keep.append(i)
    rows, images = [rows[i] for i in keep], [images[i] for i in keep]
    WORK.mkdir(); ROOT.mkdir(exist_ok=True)
    np.savez_compressed(WORK / 'inputs.npz', images=np.stack(images)); save(WORK / 'rows.json', rows)
    save(ROOT / 'data_audit.json', {'counts': {s: dict(Counter(r['chord'] for r in rows if r['split'] == s)) for s in ('train', 'development', 'new_pilot')},
         'sources': sources, 'windows': decisions, 'protocol_sha256': sha256(PROTOCOL),
         'inputs_sha256': sha256(WORK / 'inputs.npz'), 'rows_sha256': sha256(WORK / 'rows.json'),
         'parent_data_audit_sha256': sha256('results/eight_chord_broad_2026_11_09/data_audit.json'), 'exact_training_duplicates_removed': duplicates,
         'swift_original_receipt_sha256': sha256(swift / 'receipt.json'),
         'limits': 'Provisional AI-reviewed teaching labels. Good Guitarist is one correlated source; two windows are not necessarily two holds. Public photo person overlap unresolved. Swift is now training, not blind.'})
    print('Teaching data prepared; review exact inputs before any training or scoring.', flush=True)


def verify_inputs():
    audit = json.loads((ROOT / 'data_audit.json').read_text())
    if any(sha256(WORK / filename) != audit[key] for filename, key in [('inputs.npz', 'inputs_sha256'), ('rows.json', 'rows_sha256')]):
        raise ValueError('Teaching model inputs changed')


def encode():
    from upload_tabs import HybridPredictor
    if (WORK / 'features.npz').exists():
        raise FileExistsError('Preserve teaching features')
    verify_inputs(); encoder = HybridPredictor().encoder
    with np.load(WORK / 'inputs.npz', allow_pickle=False) as z:
        images = z['images']
    features, available = [], []
    for i, image in enumerate(images):
        x, ok = encoder.features(image); features.append(x); available.append(ok)
        if i % 200 == 0:
            print('joint fields', i, '/', len(images), flush=True)
    np.savez_compressed(WORK / 'features.npz', features=np.stack(features), available=np.array(available))
    save(ROOT / 'features_receipt.json', {'sha256': sha256(WORK / 'features.npz'), 'rows_sha256': sha256(WORK / 'rows.json')})


def fit_kernel():
    path = ROOT / 'model.npz'
    if path.exists():
        raise FileExistsError('Preserve model6')
    verify_inputs()
    receipt = json.loads((ROOT / 'features_receipt.json').read_text())
    if sha256(WORK / 'features.npz') != receipt['sha256'] or sha256(WORK / 'rows.json') != receipt['rows_sha256']:
        raise ValueError('Teaching features changed')
    rows = json.loads((WORK / 'rows.json').read_text())
    with np.load(WORK / 'features.npz', allow_pickle=False) as z:
        ids = [i for i, r in enumerate(rows) if r['split'] == 'train' and z['available'][i]]
        state = kernel.fit(z['features'][ids], [rows[i] for i in ids])
        missing = dict(Counter(r['chord'] for r, ok in zip(rows, z['available']) if r['split'] == 'train' and not ok))
    np.savez_compressed(path, **state)
    save(ROOT / 'model_receipt.json', {'sha256': sha256(path), 'model_iteration': 6, 'usable_training_fields': len(ids),
         'unavailable_training_fields': missing, 'code_sha256': sha256(__file__), 'protocol_sha256': sha256(PROTOCOL),
         'features_receipt_sha256': sha256(ROOT / 'features_receipt.json')})
    print('Model6 frozen.', flush=True)


def train_image():
    import torch
    from joint_graph_experiment import weights
    path = ROOT / 'finetuned.pt'
    if path.exists():
        raise FileExistsError('Preserve model7')
    verify_inputs()
    torch.manual_seed(581); torch.set_num_threads(4); torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    rows = json.loads((WORK / 'rows.json').read_text()); ids = [i for i, r in enumerate(rows) if r['split'] == 'train']
    with np.load(WORK / 'inputs.npz', allow_pickle=False) as z:
        images = z['images'][ids]
    w = weights([rows[i] for i in ids]).astype(np.float32); target = np.array([neural.LABELS.index(rows[i]['chord']) for i in ids])
    parent = Path('results/eight_chord_broad_2026_11_09/finetuned.pt')
    assert sha256(parent) == json.loads((parent.parent / 'artifacts.json').read_text())['checkpoints'][parent.name]
    model, metadata = neural.load_checkpoint(parent); model.to(device); model.eval()
    optimizer = torch.optim.AdamW([{'params': model.classifier.parameters(), 'lr': .0001},
                                  {'params': model.features.parameters(), 'lr': .00003}], weight_decay=.001)
    rng = np.random.default_rng(581); losses = []; started = time.perf_counter()
    for epoch in range(1, 9):
        pairs = [(i, view) for i in range(len(images)) for view in range(3)]; order = rng.permutation(len(pairs)); total = 0.
        for start in range(0, len(order), 32):
            selected = [pairs[k] for k in order[start:start + 32]]; batch = []
            for i, view in selected:
                image = images[i]
                if view:
                    image, _ = affine_view(image, rng.uniform(-8, 8), rng.uniform(.92, 1.), rng.uniform(-1, 1, 2))
                    image = (image.astype(np.float32) * rng.uniform(.85, 1.15)).clip(0, 255).astype(np.uint8)
                batch.append(image)
            index = [i for i, _ in selected]
            x = torch.from_numpy(normalized(np.stack(batch))).to(device); y = torch.from_numpy(target[index]).long().to(device)
            weight = torch.from_numpy(w[index]).to(device); optimizer.zero_grad(set_to_none=True)
            loss = (torch.nn.functional.cross_entropy(model(x), y, reduction='none') * weight).sum() / len(index)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite teaching loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
            total += float(loss.detach().cpu()) * len(index)
        losses.append(total / len(pairs)); print('model7 epoch', epoch, 'loss', losses[-1], 'elapsed', round(time.perf_counter() - started), flush=True)
    metadata = {**metadata, 'model_iteration': 7, 'epochs': 8, 'native_training_fields': len(ids), 'training_views': len(ids) * 3,
         'parent_sha256': sha256(parent), 'data_audit_sha256': sha256(ROOT / 'data_audit.json'), 'protocol_sha256': sha256(PROTOCOL)}
    torch.save({'metadata': metadata, 'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}, path)
    neural.load_checkpoint(path)
    save(ROOT / 'artifacts.json', {'checkpoints': {path.name: sha256(path)}, 'code_sha256': sha256(__file__), 'seconds': time.perf_counter() - started})
    save(ROOT / 'losses.json', losses)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('command', choices=('prepare', 'encode', 'fit', 'train'))
    args = parser.parse_args(); {'prepare': prepare, 'encode': encode, 'fit': fit_kernel, 'train': train_image}[args.command]()
