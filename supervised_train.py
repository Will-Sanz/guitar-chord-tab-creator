"""Grouped supervised pilot. Fit never evaluates external inputs; score is explicit."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import time
import numpy as np
from core import knn, metrics
from supervised_model import LABELS, PREPROCESS, ARCHITECTURE, normalized, new_network, load_checkpoint, sha256

FIELDS = ('frame_id', 'hold_id', 'instructor_id', 'source_id', 'setup_id', 'chord', 'split', 'seconds')
FROZEN_EPOCHS = (10, 20, 30)
TUNE_EPOCHS = (5, 10, 15)


def validate_rows(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError('Need frame manifest rows')
    identities, source_instructors, holds, frames = {}, {}, {}, set()
    support = defaultdict(set)
    for row in rows:
        if any(key not in row for key in FIELDS) or row['chord'] not in LABELS or row['split'] not in ('train', 'external', 'secondary'):
            raise ValueError('Invalid manifest fields, class or split')
        if any(not isinstance(row[k], str) or not row[k] for k in FIELDS[:-1]) or not np.isfinite(row['seconds']) or row['seconds'] < 0:
            raise ValueError('Invalid manifest identity or timestamp')
        if row['frame_id'] in frames:
            raise ValueError('Duplicate frame ID')
        frames.add(row['frame_id'])
        for field in ('instructor_id', 'source_id', 'source_sha256', 'frame_sha256'):
            if field not in row:
                continue
            key = field, row[field]
            if key in identities and identities[key] != row['split']:
                raise ValueError(f'{field} crosses splits')
            identities[key] = row['split']
        for field in ('source_id', 'source_sha256', 'frame_sha256', 'setup_id'):
            if field in row:
                source_key = field, row[field]
                if source_key in source_instructors and source_instructors[source_key] != row['instructor_id']:
                    raise ValueError(f'{field} crosses instructors')
                source_instructors[source_key] = row['instructor_id']
        key = row['hold_id']
        identity = tuple(row[k] for k in ('instructor_id', 'source_id', 'setup_id', 'chord', 'split'))
        if key in holds and holds[key][0] != identity:
            raise ValueError('Inconsistent hold identity or label')
        holds.setdefault(key, (identity, []))[1].append(row['seconds'])
        support[row['split'], row['instructor_id'], row['chord']].add(key)
    for identity, seconds in holds.values():
        if len(seconds) > 2 and identity[-1] != 'secondary' or len(set(seconds)) != len(seconds):
            raise ValueError('More than two frames/hold or duplicate timestamp')
    for split, instructor in {(r['split'], r['instructor_id']) for r in rows}:
        if split == 'secondary':
            continue
        for chord in LABELS:
            count = len(support[split, instructor, chord])
            if count < (5 if split == 'external' else 1):
                raise ValueError('Insufficient per-instructor class/hold support')
    return sorted({r['instructor_id'] for r in rows if r['split'] == 'train'})


def sample_weights(rows):
    """Every instructor, chord, hold, then frame has equal hierarchical weight."""
    cells, hold_frames = defaultdict(set), Counter(r['hold_id'] for r in rows)
    instructors = {r['instructor_id'] for r in rows}
    for row in rows:
        cells[row['instructor_id'], row['chord']].add(row['hold_id'])
    if any((i, c) not in cells for i in instructors for c in LABELS):
        raise ValueError('Training partition lacks instructor/class support')
    weights = np.array([len(rows) / (len(instructors) * len(LABELS) *
                        len(cells[r['instructor_id'], r['chord']]) * hold_frames[r['hold_id']]) for r in rows], np.float32)
    return weights


def evaluate(rows, probabilities):
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(rows), 3) or not np.isfinite(probabilities).all() or np.any(probabilities < 0) or not np.allclose(probabilities.sum(1), 1, atol=1e-5):
        raise ValueError('Invalid probability/vote matrix')
    predictions = np.array(LABELS)[probabilities.argmax(1)].tolist()
    hold_indices = defaultdict(list)
    for i, row in enumerate(rows):
        hold_indices[row['hold_id']].append(i)
    hold_rows, hold_predictions = [], []
    for indices in hold_indices.values():
        hold_rows.append(rows[indices[0]])
        hold_predictions.append(LABELS[int(probabilities[indices].mean(0).argmax())])
    def report(subrows, preds):
        result = metrics([r['chord'] for r in subrows], preds, labels=LABELS)
        matrix = np.array(result['confusion_matrix'])
        result['recall'] = {label: float(matrix[i, i] / matrix[i].sum()) if matrix[i].sum() else None for i, label in enumerate(LABELS)}
        result['unknown_count'] = preds.count('unknown')
        result['coverage'] = 1 - result['unknown_count'] / len(preds)
        return result
    result = {'frame': report(rows, predictions), 'hold': report(hold_rows, hold_predictions)}
    for field in ('instructor_id', 'source_id'):
        result[field] = {}
        for value in sorted({r[field] for r in rows}):
            fi = [i for i, r in enumerate(rows) if r[field] == value]
            hi = [i for i, r in enumerate(hold_rows) if r[field] == value]
            result[field][value] = {'frame': report([rows[i] for i in fi], [predictions[i] for i in fi]),
                                    'hold': report([hold_rows[i] for i in hi], [hold_predictions[i] for i in hi])}
    return result


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_data(inputs, manifest):
    rows = json.loads(Path(manifest).read_text())
    validate_rows(rows)
    with np.load(inputs, allow_pickle=False) as archive:
        data = {key: archive[key] for key in ('hand', 'context', 'appearance_hand', 'appearance_context')}
    for key, value in data.items():
        expected = (len(rows), 512) if key.startswith('appearance') else (len(rows), 224, 224, 3)
        if value.shape != expected or not np.isfinite(value).all() or not key.startswith('appearance') and value.dtype != np.uint8:
            raise ValueError(f'Invalid {key} array')
    return rows, data


def seed_all(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)


def pretrained(weights):
    import torch
    from torchvision.models import mobilenet_v2
    model = mobilenet_v2(weights=None)
    state = torch.load(weights, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.classifier = torch.nn.Linear(model.last_channel, 3)
    model.eval()
    return model


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def cached_features(model, images):
    import torch
    prefix, features = [], []
    with torch.inference_mode():
        for start in range(0, len(images), 16):
            x = torch.from_numpy(normalized(images[start:start + 16]))
            p = model.features[:14](x)
            prefix.append(p.clone())
            features.append(model.features[14:](p).mean((2, 3)).clone())
    # Outside inference_mode copies can participate in autograd with trainable tail.
    return torch.cat(prefix).clone(), torch.cat(features).clone()


def train_stage(model, values, rows, epochs, stage, seed, valid_values=None):
    import torch
    model.eval()  # BatchNorm running statistics stay pretrained in BOTH stages.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.classifier.parameters():
        parameter.requires_grad_(True)
    groups = [{'params': model.classifier.parameters(), 'lr': .001}]
    if stage == 'finetuned':
        for parameter in model.features[14:].parameters():
            parameter.requires_grad_(True)
        groups.append({'params': model.features[14:].parameters(), 'lr': .0001})
    optimizer = torch.optim.AdamW(groups, weight_decay=.0001)
    labels = torch.tensor([LABELS.index(r['chord']) for r in rows])
    weights = torch.from_numpy(sample_weights(rows))
    generator = torch.Generator().manual_seed(seed)
    checkpoints, predictions, losses = {}, {}, []
    def logits(v):
        return model.classifier(v if stage == 'frozen' else model.features[14:](v).mean((2, 3)))
    for epoch in range(1, max(epochs) + 1):
        order = torch.randperm(len(rows), generator=generator)
        total_loss = 0.
        for start in range(0, len(rows), 16):
            ids = order[start:start + 16]
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(logits(values[ids]), labels[ids], reduction='none')
            weighted = loss * weights[ids]
            (weighted.sum() / len(ids)).backward()
            optimizer.step()
            total_loss += float(weighted.detach().sum())
        losses.append({'epoch': epoch, 'weighted_cross_entropy': total_loss / len(rows)})
        if epoch in epochs:
            checkpoints[epoch] = cpu_state(model)
            if valid_values is not None:
                with torch.inference_mode():
                    predictions[epoch] = torch.cat([logits(valid_values[s:s + 16]).softmax(1) for s in range(0, len(valid_values), 16)]).numpy()
    return checkpoints, predictions, losses


def save_prediction_rows(path, records):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)


def prediction_records(rows, probabilities, method, **extra):
    return [{**{key: row[key] for key in FIELDS}, 'method': method, **extra,
             'prediction': LABELS[int(p.argmax())], **{f'p_{c}': float(p[j]) for j, c in enumerate(LABELS)}}
            for row, p in zip(rows, probabilities)]


def fit(args):
    import torch, torchvision
    output = Path(args.output)
    if output.exists():
        raise FileExistsError('Choose a new fit output directory')
    rows, data = load_data(args.inputs, args.manifest)
    instructors = validate_rows(rows)
    if len(instructors) != 4:
        raise ValueError('Frozen pilot requires exactly four training instructors')
    if sha256(args.weights) != args.weights_sha256:
        raise ValueError('Pretrained weights hash differs from frozen plan')
    seed_all(args.seed)
    train_ids = [i for i, row in enumerate(rows) if row['split'] == 'train']
    train_rows = [rows[i] for i in train_ids]
    base = pretrained(args.weights)
    initial = cpu_state(base)
    output.mkdir(parents=True)
    started = time.time()
    metadata = {'architecture': ARCHITECTURE, 'labels': list(LABELS), 'preprocessing': PREPROCESS,
                'seed': args.seed, 'weights_sha256': sha256(args.weights), 'manifest_sha256': sha256(args.manifest),
                'inputs_sha256': sha256(args.inputs),
                'code_sha256': {name: sha256(Path(__file__).parent / name) for name in ('supervised_model.py', 'supervised_train.py', 'core.py')}, 'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
                'selection': 'leave-one-training-instructor-out pooled hold macro F1, earlier epoch on tie',
                'train_instructors': instructors, 'train_frames': len(train_rows),
                'train_holds': len({r['hold_id'] for r in train_rows}), 'batch_size': 16,
                'frozen_epochs': list(FROZEN_EPOCHS), 'finetuned_epochs': list(TUNE_EPOCHS),
                'backbone_learning_rate': .0001, 'head_learning_rate': .001, 'weight_decay': .0001,
                'batchnorm': 'eval, pretrained running statistics', 'unfrozen_features_start': 14}
    write_json(output / 'run_metadata.json', metadata)
    selection, cv_records = {}, []
    fixed = json.loads(Path(args.budgets).read_text()) if args.budgets else None
    for kind in ('hand', 'context'):
        print(f'Caching TRAIN ONLY {kind} features ({len(train_rows)} frames)', flush=True)
        prefix, pooled = cached_features(base, data[kind][train_ids])
        folds, frozen_scores = {}, {}
        if fixed is None:
            for instructor in instructors:
                ti = [i for i, r in enumerate(train_rows) if r['instructor_id'] != instructor]
                vi = [i for i, r in enumerate(train_rows) if r['instructor_id'] == instructor]
                model = new_network(); model.load_state_dict(initial)
                states, preds, losses = train_stage(model, pooled[ti], [train_rows[i] for i in ti], FROZEN_EPOCHS, 'frozen', args.seed, pooled[vi])
                folds[instructor] = (ti, vi, states)
                write_json(output / f'{kind}_{instructor}_frozen_loss.json', losses)
                for epoch, probabilities in preds.items():
                    frozen_scores.setdefault(epoch, []).extend(zip(vi, probabilities))
                    cv_records.extend(prediction_records([train_rows[i] for i in vi], probabilities, kind + '_frozen', fold=instructor, epoch=epoch))
            frozen_metrics = {epoch: evaluate([train_rows[i] for i, _ in pairs], np.stack([p for _, p in pairs])) for epoch, pairs in frozen_scores.items()}
            frozen_epoch = max(FROZEN_EPOCHS, key=lambda e: (frozen_metrics[e]['hold']['macro_f1'], -e))
            tuned_scores = {}
            for instructor, (ti, vi, states) in folds.items():
                model = new_network(); model.load_state_dict(states[frozen_epoch])
                _, preds, losses = train_stage(model, prefix[ti], [train_rows[i] for i in ti], TUNE_EPOCHS, 'finetuned', args.seed, prefix[vi])
                write_json(output / f'{kind}_{instructor}_finetuned_loss.json', losses)
                for epoch, probabilities in preds.items():
                    tuned_scores.setdefault(epoch, []).extend(zip(vi, probabilities))
                    cv_records.extend(prediction_records([train_rows[i] for i in vi], probabilities, kind + '_finetuned', fold=instructor, epoch=epoch))
            tuned_metrics = {epoch: evaluate([train_rows[i] for i, _ in pairs], np.stack([p for _, p in pairs])) for epoch, pairs in tuned_scores.items()}
            tuned_epoch = max(TUNE_EPOCHS, key=lambda e: (tuned_metrics[e]['hold']['macro_f1'], -e))
            selection[kind] = {'frozen_epoch': frozen_epoch, 'finetuned_epoch': tuned_epoch,
                               'frozen_cv': frozen_metrics, 'finetuned_cv': tuned_metrics}
        else:
            frozen_epoch, tuned_epoch = fixed[kind]['frozen_epoch'], fixed[kind]['finetuned_epoch']
            if frozen_epoch not in FROZEN_EPOCHS or tuned_epoch not in TUNE_EPOCHS:
                raise ValueError('Invalid fixed confirmation budgets')
            selection[kind] = {'frozen_epoch': frozen_epoch, 'finetuned_epoch': tuned_epoch,
                               'fixed_from_sha256': sha256(args.budgets)}
        print(f'{kind}: selected frozen={frozen_epoch}, finetuned={tuned_epoch}; refitting ALL train instructors', flush=True)
        model = new_network(); model.load_state_dict(initial)
        for stage, values, epoch in [('frozen', pooled, frozen_epoch), ('finetuned', prefix, tuned_epoch)]:
            states, _, losses = train_stage(model, values, train_rows, (epoch,), stage, args.seed)
            write_json(output / f'{kind}_refit_{stage}_loss.json', losses)
            torch.save({'metadata': {**metadata, 'input': kind, 'stage': stage,
                                    'selected_frozen_epoch': frozen_epoch, 'selected_finetuned_epoch': tuned_epoch},
                        'state_dict': states[epoch]}, output / f'{kind}_{stage}.pt')
        write_json(output / 'selection.json', selection)
    if cv_records:
        save_prediction_rows(output / 'cv_predictions.csv', cv_records)
    write_json(output / 'artifacts.json', {'seconds': time.time() - started,
               'checkpoint_sha256': {p.name: sha256(p) for p in sorted(output.glob('*.pt'))}})


def score(args):
    import torch
    output = Path(args.output)
    if output.exists():
        raise FileExistsError('Choose a new score output directory')
    rows, data = load_data(args.inputs, args.manifest)
    fitdir = Path(args.fit)
    training = json.loads((fitdir / 'run_metadata.json').read_text())
    artifacts = json.loads((fitdir / 'artifacts.json').read_text())
    if training['manifest_sha256'] != sha256(args.manifest) or training['inputs_sha256'] != sha256(args.inputs):
        raise ValueError('Inputs differ from frozen fit dataset')
    ids = [i for i, r in enumerate(rows) if r['split'] == args.split]
    ti = [i for i, r in enumerate(rows) if r['split'] == 'train']
    if not ids:
        raise ValueError('No requested evaluation rows')
    selected = [rows[i] for i in ids]
    seed_all(training['seed'])
    results, records = {}, []
    for kind in ('hand', 'context'):
        for stage in ('frozen', 'finetuned'):
            path = fitdir / f'{kind}_{stage}.pt'
            if sha256(path) != artifacts['checkpoint_sha256'].get(path.name):
                raise ValueError('Checkpoint hash differs from completed fit')
            model, meta = load_checkpoint(path)
            if meta['input'] != kind or meta['stage'] != stage or meta['seed'] != training['seed']:
                raise ValueError('Checkpoint method/seed identity differs')
            if meta['manifest_sha256'] != training['manifest_sha256'] or meta['inputs_sha256'] != training['inputs_sha256']:
                raise ValueError('Checkpoint data identity differs')
            with torch.inference_mode():
                p = np.concatenate([model(torch.from_numpy(normalized(data[kind][ids[s:s + 16]]))).softmax(1).numpy() for s in range(0, len(ids), 16)])
            method = kind + '_' + stage
            results[method] = evaluate(selected, p)
            records.extend(prediction_records(selected, p, method))
        features = data['appearance_' + kind]
        labels = np.array([rows[i]['chord'] for i in ti])
        preds = [knn(features[ti], labels, features[i], 3)[0] for i in ids]
        # One-hot frame decisions make hold aggregation a majority vote with fixed ties.
        p = np.eye(3)[[LABELS.index(c) for c in preds]]
        method = 'appearance_' + kind
        results[method] = evaluate(selected, p)
        records.extend(prediction_records(selected, p, method))
    for c in LABELS:
        p = np.tile(np.eye(3)[LABELS.index(c)], (len(ids), 1))
        method = 'constant_' + c
        results[method] = evaluate(selected, p)
        records.extend(prediction_records(selected, p, method))
    output.mkdir(parents=True)
    save_prediction_rows(output / 'predictions.csv', records)
    write_json(output / 'metrics.json', results)
    write_json(output / 'provenance.json', {'fit': str(fitdir), 'fit_metadata_sha256': sha256(fitdir / 'run_metadata.json'),
               'manifest_sha256': sha256(args.manifest), 'inputs_sha256': sha256(args.inputs),
               'split': args.split, 'frames': len(ids), 'holds': len({r['hold_id'] for r in selected}),
               'aggregation_unit': 'correlated_clip_strum_group' if args.split == 'secondary' else 'independent_reformed_hold',
               'aggregation_note': ('Old 40-frame regression is frame-level only; grouped summaries are correlated clip/strum groups, not independent holds.'
                                    if args.split == 'secondary' else 'Reformed performances still share their instructor and lesson conditions.'),
               'checkpoint_sha256': {p.name: sha256(p) for p in sorted(fitdir.glob('*.pt'))},
               'note': 'External scores are exposed development from this point; no final test scored.'})
    print(json.dumps({method: value['hold'] for method, value in results.items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    for name in ('fit', 'score'):
        p = subs.add_parser(name)
        p.add_argument('--inputs', type=Path, required=True); p.add_argument('--manifest', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        if name == 'fit':
            p.add_argument('--weights', type=Path, required=True); p.add_argument('--weights-sha256', required=True)
            p.add_argument('--seed', type=int, default=581)
            p.add_argument('--budgets', type=Path, help='Frozen initial selection.json, for confirmation only')
        else:
            p.add_argument('--fit', type=Path, required=True); p.add_argument('--split', choices=('external', 'secondary'), default='external')
    args = parser.parse_args()
    (fit if args.command == 'fit' else score)(args)


if __name__ == '__main__':
    main()
