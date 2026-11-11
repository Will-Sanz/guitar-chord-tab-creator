"""Matched softmax heads after the cheap kernel RGB control failed."""
import json
import time
import numpy as np
import torch
from joint_graph_experiment import weights
from ta_edge_experiment import ROOT, WORK, LABELS, training_indices, records, summarize
from supervised_model import sha256
from train_basic_chords import save


def head(x, rows, epochs, validation=None):
    torch.manual_seed(581)
    w = weights(rows).astype(np.float32); mean = np.average(x, axis=0, weights=w)
    std = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w)).clip(.05)
    z = torch.from_numpy(((x - mean) / std).clip(-12, 12).astype(np.float32))
    y = torch.tensor([LABELS.index(r['chord']) for r in rows]); w = torch.from_numpy(w)
    model = torch.nn.Linear(x.shape[1], len(LABELS)); optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    rng = np.random.default_rng(581); history = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x)); total = 0.
        for s in range(0, len(order), 64):
            ids = order[s:s + 64]; optimizer.zero_grad(set_to_none=True)
            loss = (torch.nn.functional.cross_entropy(model(z[ids]), y[ids], reduction='none') * w[ids]).mean()
            assert torch.isfinite(loss)
            loss.backward(); optimizer.step(); total += float(loss.detach()) * len(ids)
        if validation is not None and epoch in (20, 40, 80):
            vx, vr = validation
            state = {'mean': mean, 'std': std, 'weight': model.weight.detach().numpy().copy(), 'bias': model.bias.detach().numpy().copy()}
            history.append({'epoch': epoch, 'loss': total / len(x), 'validation': summarize(records(vr, predict(vx, state), LABELS), LABELS)})
    return {'mean': mean, 'std': std, 'weight': model.weight.detach().numpy().copy(), 'bias': model.bias.detach().numpy().copy()}, history


def predict(x, state):
    z = ((x - state['mean']) / state['std']).clip(-12, 12).astype(np.float32)
    logits = z @ state['weight'].T + state['bias']; logits -= logits.max(1, keepdims=True)
    p = np.exp(logits); return p / p.sum(1, keepdims=True)


def main():
    output = ROOT / 'eight_softmax'; output.mkdir(exist_ok=True)
    if (output / 'results.json').exists():
        raise FileExistsError('Preserve first softmax comparison')
    torch.set_num_threads(4)
    audit = json.loads((ROOT / 'data_audit.json').read_text())
    assert sha256(WORK / 'features.npz') == audit['features_sha256'] and sha256(WORK / 'rows.json') == audit['rows_sha256']
    rows = json.loads((WORK / 'rows.json').read_text()); train = training_indices(rows, False)
    validation = np.array([i for i in train if rows[i]['corpus'] == 'justin_sandercoe']); fitting = np.setdiff1d(train, validation)
    with np.load(WORK / 'features.npz', allow_pickle=False) as z:
        rgb, canny, pidi, baseline = z['rgb'], z['canny'], z['pidinet'], z['model7_probabilities']
    branches = {'rgb': rgb, 'canny_lines': canny, 'pidinet_lines': pidi, 'rgb_canny': np.c_[rgb, canny], 'rgb_pidinet': np.c_[rgb, pidi]}
    selection, probabilities = {}, {}; started = time.perf_counter()
    for name, x in branches.items():
        _, history = head(x[fitting], [rows[i] for i in fitting], 80, (x[validation], [rows[i] for i in validation]))
        chosen = max(history, key=lambda h: (h['validation']['balanced_accuracy'], -h['epoch']))
        state, _ = head(x[train], [rows[i] for i in train], chosen['epoch']); path = output / (name + '.npz')
        np.savez_compressed(path, **state)
        with np.load(path, allow_pickle=False) as z:
            reloaded = {k: z[k] for k in z.files}
        np.testing.assert_allclose(predict(x[:8], state), predict(x[:8], reloaded), atol=1e-7)
        selection[name] = {'epoch': chosen['epoch'], 'validation': history}; probabilities[name] = predict(x, state)
        print('softmax', name, 'epoch', chosen['epoch'], 'validation', chosen['validation']['balanced_accuracy'], 'seconds', round(time.perf_counter() - started), flush=True)
    selection['primary'] = max(branches, key=lambda name: (max(h['validation']['balanced_accuracy'] for h in selection[name]['validation']), -list(branches).index(name)))
    save(output / 'selection.json', selection)
    save(output / 'freeze.json', {'checkpoints': {p.name: sha256(p) for p in output.glob('*.npz')}, 'selection_sha256': sha256(output / 'selection.json'), 'code_sha256': sha256(__file__)})
    probabilities['retained_model7'] = baseline; results, ledger = {}, {}
    for name, p in probabilities.items():
        results[name], ledger[name] = {}, {}
        for scope in ('good_guitarist', 'marty', 'released', 'tutorial', 'will', 'hf'):
            ids = [i for i, r in enumerate(rows) if r['benchmark'] == scope]
            rr = records([rows[i] for i in ids], p[ids], LABELS); ledger[name][scope] = rr; results[name][scope] = summarize(rr, LABELS)
        print(name, {k: f'{v["correct"]}/{v["total"]}' for k, v in results[name].items()}, flush=True)
    save(output / 'results.json', results); save(output / 'predictions.json', ledger)


if __name__ == '__main__':
    main()
