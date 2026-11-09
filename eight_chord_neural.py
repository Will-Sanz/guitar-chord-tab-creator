"""Eight-chord MobileNet training and inference, separate from historical three-class code."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time
import cv2
import numpy as np
from basic_chords import LABELS
from basic_chords_rgb import BACKBONE, BACKBONE_SHA
from chord_geometry import affine_view
from eight_chord_data import WORK, VIDEO_ROI
from supervised_model import PREPROCESS, normalized, prepare_rgb, sha256
from train_basic_chords import save, metrics, exclusion

ROOT = Path('results/eight_chord_neural_2026_11_09')
ARCHITECTURE = 'mobilenet_v2.linear9_basic_v1'


def network():
    import torch
    from torchvision.models import mobilenet_v2
    result = mobilenet_v2(weights=None)
    result.classifier = torch.nn.Linear(1280, len(LABELS))
    return result


def load_checkpoint(path):
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    meta, state = checkpoint['metadata'], checkpoint['state_dict']
    if meta['architecture'] != ARCHITECTURE or tuple(meta['labels']) != LABELS or meta['preprocessing'] != PREPROCESS or meta['stage'] not in ('frozen', 'finetuned'):
        raise ValueError('Unsupported eight-chord image checkpoint')
    if not all(isinstance(value, torch.Tensor) and torch.isfinite(value).all() for value in state.values()):
        raise ValueError('Nonfinite image checkpoint')
    result = network(); result.load_state_dict(state, strict=True); result.eval()
    return result, meta


class Predictor:
    labels = LABELS[:-1]

    def __init__(self, path=ROOT / 'finetuned.pt'):
        import torch
        torch.set_num_threads(4)
        path = Path(path)
        receipt = json.loads((path.parent / 'artifacts.json').read_text())
        if sha256(path) != receipt['checkpoints'][path.name]:
            raise ValueError('Eight-chord neural checkpoint changed')
        self.model, meta = load_checkpoint(path)
        self.metadata = {'name': 'Eight basic chords / ' + meta['stage'] + ' MobileNetV2',
             'labels': list(self.labels), 'model_sha256': sha256(path), 'experimental': True}

    def predict_bgr(self, crop):
        import torch
        with torch.inference_mode():
            p = self.model(torch.from_numpy(normalized(prepare_rgb(crop)[None]))).softmax(1)[0].numpy()
        label = LABELS[int(p.argmax())] if p.max() >= .4 else 'unknown'
        return label, float(p.max())


def train():
    import torch
    from joint_graph_experiment import weights
    from supervised_train import pretrained
    if (ROOT / 'artifacts.json').exists() or (ROOT / 'frozen.pt').exists():
        raise FileExistsError('Preserve the first neural fits')
    torch.manual_seed(581); torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)
    rng = np.random.default_rng(581)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    audit = json.loads((WORK / 'audit.json').read_text())
    if sha256(WORK / 'inputs.npz') != audit['inputs_sha256'] or sha256(WORK / 'rows.json') != audit['rows_sha256'] or sha256(BACKBONE) != BACKBONE_SHA:
        raise ValueError('Neural training inputs or backbone changed')
    rows = json.loads((WORK / 'rows.json').read_text())
    ids = [i for i, row in enumerate(rows) if row['split'] == 'train']
    with np.load(WORK / 'inputs.npz', allow_pickle=False) as z:
        originals = z['images'][ids]
    fitted_rows = [{**rows[i], 'view': view} for i in ids for view in range(3)]
    weighted = torch.from_numpy(weights(fitted_rows).astype(np.float32))
    targets = torch.tensor([LABELS.index(r['chord']) for r in fitted_rows])
    model = pretrained(BACKBONE)
    model.classifier = torch.nn.Linear(1280, len(LABELS)); model.eval(); model.to(device)
    prefixes, pooled, batch = [], [], []
    started = time.perf_counter()
    def flush():
        if not batch:
            return
        with torch.inference_mode():
            value = torch.from_numpy(normalized(np.stack(batch))).to(device)
            prefix = model.features[:14](value)
            feature = model.features[14:](prefix).mean((2, 3))
            prefixes.append(prefix.cpu().half()); pooled.append(feature.cpu())
        batch.clear()
    for i, image in enumerate(originals):
        for view in range(3):
            transformed = image
            if view:
                transformed, _ = affine_view(image, rng.uniform(-8, 8), rng.uniform(.92, 1.), rng.uniform(-1, 1, 2))
                transformed = (transformed.astype(np.float32) * rng.uniform(.85, 1.15)).clip(0, 255).astype(np.uint8)
            batch.append(transformed)
            if len(batch) == 32:
                flush()
        if i % 200 == 0:
            print('training images cached', i, '/', len(originals), 'device', device, flush=True)
    flush(); del originals
    prefix, features = torch.cat(prefixes), torch.cat(pooled)
    del prefixes, pooled
    # Copies outside inference_mode allow gradients in the trainable tail.
    prefix, features = prefix.clone(), features.clone()
    losses = {}
    generator = torch.Generator().manual_seed(581)
    for stage, epochs, head_lr in [('frozen', 15, .001), ('finetuned', 10, .0005)]:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.classifier.parameters():
            parameter.requires_grad_(True)
        groups = [{'params': model.classifier.parameters(), 'lr': head_lr}]
        if stage == 'finetuned':
            for parameter in model.features[14:].parameters():
                parameter.requires_grad_(True)
            groups.append({'params': model.features[14:].parameters(), 'lr': .0001})
        optimizer = torch.optim.AdamW(groups, weight_decay=.0001)
        stage_losses = []
        for epoch in range(1, epochs + 1):
            order = torch.randperm(len(fitted_rows), generator=generator)
            total = 0.
            for start in range(0, len(order), 32):
                index = order[start:start + 32]
                values = (features[index] if stage == 'frozen' else prefix[index].float()).to(device)
                target, weight = targets[index].to(device), weighted[index].to(device)
                optimizer.zero_grad(set_to_none=True)
                if stage == 'finetuned':
                    values = model.features[14:](values).mean((2, 3))
                logits = model.classifier(values)
                loss = (torch.nn.functional.cross_entropy(logits, target, reduction='none') * weight).sum() / len(index)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite neural training loss')
                loss.backward(); optimizer.step(); total += float(loss.detach().cpu()) * len(index)
            stage_losses.append(total / len(order))
            print(stage, epoch, 'loss', stage_losses[-1], 'elapsed', round(time.perf_counter() - started), flush=True)
        meta = {'architecture': ARCHITECTURE, 'labels': list(LABELS), 'preprocessing': PREPROCESS,
              'stage': stage, 'epochs': epochs, 'model_iteration': 3 if stage == 'frozen' else 4,
              'native_training_fields': len(ids), 'training_views': len(fitted_rows), 'seed': 581,
              'device': str(device), 'torch': str(torch.__version__), 'backbone_sha256': BACKBONE_SHA,
              'data_audit_sha256': sha256(WORK / 'audit.json'),
              'protocol_sha256': sha256(Path('results/basic_chords_2026_11_09/PROTOCOL_NEURAL.md'))}
        state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        torch.save({'metadata': meta, 'state_dict': state}, ROOT / (stage + '.pt'))
        loaded, _ = load_checkpoint(ROOT / (stage + '.pt'))
        for key, value in loaded.state_dict().items():
            assert torch.equal(value, state[key])
        losses[stage] = stage_losses
    save(ROOT / 'losses.json', losses)
    save(ROOT / 'artifacts.json', {'checkpoints': {p.name: sha256(p) for p in ROOT.glob('*.pt')},
         'both_frozen_before_development_forward_passes': True, 'seconds': time.perf_counter() - started,
         'code_sha256': sha256(__file__), 'data_code_sha256': sha256('eight_chord_data.py'),
         'MPS_bit_identical_retraining_claimed': False})


def probabilities(model, images):
    import torch
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(normalized(images[i:i + 16]))).softmax(1).numpy() for i in range(0, len(images), 16)])


def labels_from(p):
    labels = p.argmax(1); labels[p.max(1) < .4] = len(LABELS) - 1
    return labels


def grouped(rows, p):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r['hold_id']].append(i)
    observations = []
    for ids in groups.values():
        truth = rows[ids[0]]['chord']
        assert all(rows[i]['chord'] == truth for i in ids)
        q = p[ids].mean(0)
        observations.append({'truth': truth, 'prediction': LABELS[int(labels_from(q[None])[0])], 'samples': len(ids)})
    return observations


def score():
    import torch
    from ta_chords_experiment import load_inputs
    from joint_graph_experiment import DATA
    from upload_tabs import analyze_video
    if (ROOT / 'results.json').exists():
        raise FileExistsError('Preserve first neural evaluation')
    torch.set_num_threads(4)
    receipt = json.loads((ROOT / 'artifacts.json').read_text())
    rows = json.loads((WORK / 'rows.json').read_text())
    ids = [i for i, r in enumerate(rows) if r['split'] == 'development']
    development = [rows[i] for i in ids]
    with np.load(WORK / 'inputs.npz', allow_pickle=False) as z:
        images = z['images'][ids]
    old_rows, old_images, _ = load_inputs(DATA, 'evaluation')
    excluded = exclusion()
    results, ledger, runtime = {}, {}, {}
    for stage in ('frozen', 'finetuned'):
        path = ROOT / (stage + '.pt')
        if sha256(path) != receipt['checkpoints'][path.name]:
            raise ValueError('Frozen image model changed')
        model, _ = load_checkpoint(path)
        p = probabilities(model, images)
        frame = [{'truth': r['chord'], 'prediction': LABELS[int(v)]} for r, v in zip(development, labels_from(p))]
        holds = grouped(development, p)
        old_p = probabilities(model, old_images)
        external_ids = [i for i, r in enumerate(old_rows) if r['split'] == 'external' and r['instructor_id'] != excluded]
        tutorial = grouped([old_rows[i] for i in external_ids], old_p[external_ids])
        secondary_ids = [i for i, r in enumerate(old_rows) if r['split'] == 'secondary']
        secondary = [{'truth': old_rows[i]['chord'], 'prediction': LABELS[int(v)]} for i, v in zip(secondary_ids, labels_from(old_p[secondary_ids]))]
        ledgers = {'video_development_frames': frame, 'video_development_holds': holds,
                   'tutorial_filtered': tutorial, 'will_reused_frames': secondary}
        summaries = {k: metrics([LABELS.index(r['truth']) for r in v], [LABELS.index(r['prediction']) for r in v]) for k, v in ledgers.items()}
        # Em is absent from the released video labels: keep this five-clip check separate.
        predictor = Predictor(path)
        clips = {}
        for chord in ('G', 'C', 'D', 'Em', 'Am'):
            value = analyze_video(Path('data/recorded_strums/clips') / (chord + '_strum3.mp4'), (.45, .20, .92, .85), predictor)
            counts = Counter(s['chord'] for s in value['samples'])
            clips[chord] = {'samples': len(value['samples']), 'correct_samples': counts[chord], 'calls': dict(counts), 'segments': value['segments']}
        primary = summaries['video_development_holds']
        present = ('G', 'C', 'D', 'A', 'E', 'Am', 'Dm')
        passed = primary['macro_f1_present_chords'] >= .8 and all(primary['per_class'][c]['recall'] is not None and primary['per_class'][c]['recall'] >= .6 for c in present)
        results[stage] = {'benchmarks': summaries, 'known_input_will_clips': clips, 'seven_chord_readiness_target_passed': passed,
                          'Em_in_primary_video_benchmark': False}
        ledger[stage] = ledgers
        times = []
        for i in range(110):
            start = time.perf_counter(); predictor.predict_bgr(images[i % 10][..., ::-1].copy())
            if i >= 10:
                times.append((time.perf_counter() - start) * 1000)
        runtime[stage] = {'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95)), 'fields': 10, 'warmup': 10, 'calls': 100,
                          'scope': 'CPU preprocessing + neural inference, no video decoding or tab rendering'}
        print(stage, json.dumps({'benchmarks': {k: {c: f'{v["correct"]}/{v["total"]}' for c, v in r['per_class'].items() if v['total']} for k, r in summaries.items()}, 'clips': clips, 'target_passed': passed}), flush=True)
    save(ROOT / 'predictions.json', ledger)
    save(ROOT / 'results.json', results)
    save(ROOT / 'latency.json', runtime)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('train', 'score'))
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    {'train': train, 'score': score}[args.command]()
