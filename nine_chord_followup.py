"""One bounded nine-chord RGB fine-tune, selected without benchmark feedback."""
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from basic_chords_rgb import BACKBONE, BACKBONE_SHA
from chord_geometry import affine_view
from joint_graph_experiment import weights
from supervised_model import normalized, sha256
from supervised_train import pretrained, cpu_state
from ta_edge_experiment import WORK, ROOT, LABELS as EIGHT_LABELS, nine_rows, training_indices, records, summarize
from train_basic_chords import save

LABELS = EIGHT_LABELS[:-1] + ('F', 'unknown')
OUT = ROOT / 'nine_finetune'


def network():
    torch.manual_seed(581)
    result = pretrained(BACKBONE)
    result.classifier = torch.nn.Linear(1280, len(LABELS))
    return result.eval()


def probabilities(model, images, device):
    result = []
    with torch.inference_mode():
        for s in range(0, len(images), 32):
            result.append(model(torch.from_numpy(normalized(images[s:s + 32])).to(device)).softmax(1).cpu().numpy())
    return np.concatenate(result)


def train():
    if (OUT / 'freeze.json').exists():
        raise FileExistsError('Preserve first nine-chord fine-tune')
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4); cv2.setNumThreads(2)
    torch.use_deterministic_algorithms(True, warn_only=True)
    assert sha256(BACKBONE) == BACKBONE_SHA
    audit = json.loads((ROOT / 'data_audit.json').read_text())
    assert sha256(WORK / 'inputs.npz') == audit['inputs_sha256'] and sha256(WORK / 'rows.json') == audit['rows_sha256']
    rows = nine_rows(json.loads((WORK / 'rows.json').read_text()))
    with np.load(WORK / 'inputs.npz', allow_pickle=False) as z:
        images = z['images']
    train_ids = training_indices(rows, True)
    validation = np.array([i for i in train_ids if rows[i].get('corpus') == 'justin_sandercoe'] +
                          [i for i, r in enumerate(rows) if r['benchmark'] == 'f_photo_valid'])
    fit_ids = np.setdiff1d(train_ids, validation)
    assert not ({rows[i]['hold_id'] for i in fit_ids} & {rows[i]['hold_id'] for i in validation})
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    history = []; started = time.perf_counter()
    selected_epoch = None
    for stage, ids in [('selection', fit_ids), ('refit', train_ids)]:
        model = network().to(device); rng = np.random.default_rng(581)
        w = weights([rows[i] for i in ids]).astype(np.float32)
        targets = np.array([LABELS.index(rows[i]['chord']) for i in ids])
        optimizer = torch.optim.AdamW([{'params': model.features.parameters(), 'lr': .0001},
                                       {'params': model.classifier.parameters(), 'lr': .0005}], weight_decay=.001)
        for epoch in range(1, (6 if stage == 'selection' else selected_epoch) + 1):
            order = rng.permutation(len(ids)); total = 0.
            for s in range(0, len(ids), 32):
                local = order[s:s + 32]; batch = []
                for j in local:
                    im = images[ids[j]]
                    im, _ = affine_view(im, rng.uniform(-15, 15), rng.uniform(.85, 1.), rng.uniform(-1, 1, 2))
                    contrast = rng.uniform(.75, 1.25); brightness = rng.uniform(-20, 20)
                    im = ((im.astype(np.float32) - 128) * contrast + 128 + brightness).clip(0, 255).astype(np.uint8)
                    batch.append(im)
                x = torch.from_numpy(normalized(np.stack(batch))).to(device)
                y = torch.from_numpy(targets[local]).long().to(device); weight = torch.from_numpy(w[local]).to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = (torch.nn.functional.cross_entropy(model(x), y, reduction='none') * weight).mean()
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
                total += float(loss.detach().cpu()) * len(local)
            item = {'stage': stage, 'epoch': epoch, 'loss': total / len(ids), 'elapsed_seconds': time.perf_counter() - started}
            if stage == 'selection':
                p = probabilities(model, images[validation], device)
                item['validation'] = summarize(records([rows[i] for i in validation], p, LABELS), LABELS)
            history.append(item); save(OUT / 'history.json', history)
            print(stage, epoch, 'loss', round(item['loss'], 4), 'validation', item.get('validation', {}).get('balanced_accuracy'),
                  'seconds', round(item['elapsed_seconds']), flush=True)
        if stage == 'selection':
            selected_epoch = max(history, key=lambda h: (h['validation']['balanced_accuracy'], -h['epoch']))['epoch']
            save(OUT / 'selection.json', {'epoch': selected_epoch, 'max_epochs': 6, 'selection': 'Justin training instructor + seven F validation photos only'})
        else:
            checkpoint = OUT / 'model.pt'
            torch.save({'metadata': {'architecture': 'mobilenet_v2.linear10_nine_v1', 'labels': LABELS, 'epochs': selected_epoch,
                        'imagenet_sha256': BACKBONE_SHA, 'inputs_sha256': audit['inputs_sha256'], 'device': str(device)}, 'state_dict': cpu_state(model)}, checkpoint)
            save(OUT / 'freeze.json', {'model_sha256': sha256(checkpoint), 'selection_sha256': sha256(OUT / 'selection.json'),
                 'code_sha256': sha256(__file__), 'fit_before_evaluation': True, 'seconds': time.perf_counter() - started})
    # The checkpoint is frozen before any historical comparison is scored.
    p = probabilities(model, images, device); results, ledger = {}, {}
    for scope in sorted({r['benchmark'] for r in rows} - {'train', 'f_photo_train', 'f_photo_valid'}):
        ids = [i for i, r in enumerate(rows) if r['benchmark'] == scope]
        rr = records([rows[i] for i in ids], p[ids], LABELS); ledger[scope] = rr; results[scope] = summarize(rr, LABELS)
    save(OUT / 'results.json', results); save(OUT / 'predictions.json', ledger)
    print('final', {k: f'{v["correct"]}/{v["total"]}' for k, v in results.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('command', choices=('train',))
    parser.parse_args(); train()
