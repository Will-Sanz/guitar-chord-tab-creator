"""C-focused DINOv2 comparison; select on training instructors, score separately."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from supervised_model import LABELS, sha256
from supervised_train import seed_all, write_json
from ta_chords_experiment import load_inputs, hierarchical_weights, grouped_metrics, probabilities
from transformer_chords import ASSETS, BASELINE, REVISION, WEIGHTS_SHA, image_features, load_encoder

ROOT = Path(__file__).resolve().parent
OLD = ROOT / 'results/ta_feedback_2026_11_08'
PLAN = ROOT / 'results/transformer_c_2026_11_08/PLAN.md'
EPOCHS = (10, 20, 30)
FEATURES = ('cls', 'cls_mean')
C_WEIGHTS = (1, 2)


def originals(data, split):
    rows, images, audit = load_inputs(data, split)
    ids = [i for i, row in enumerate(rows) if row['view'] == 0]
    return [rows[i] for i in ids], images[ids], audit


def encode(data, split, assets, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    rows, images, audit = originals(data, split)
    model = load_encoder(assets); values = []; started = time.perf_counter()
    for s in range(0, len(images), 8):
        values.append(image_features(model, images[s:s + 8]))
        if s % 256 == 0:
            print(f'{split}: {s}/{len(images)}', flush=True)
    np.savez_compressed(output, features=np.concatenate(values))
    write_json(output.with_suffix('.json'), {'split': split, 'rows': [r['frame_id'] for r in rows],
        'manifest_sha256': audit['manifest_sha256'], 'inputs_sha256': audit['inputs_sha256'],
        'features_sha256': sha256(output), 'revision': REVISION, 'weights_sha256': WEIGHTS_SHA,
        'seconds': time.perf_counter() - started})
    print(f'Encoded {len(images)} {split} originals in {time.perf_counter()-started:.1f}s', flush=True)


def load_encoded(data, feature_path, split):
    rows, _, audit = originals(data, split); feature_path = Path(feature_path)
    meta = json.loads(feature_path.with_suffix('.json').read_text())
    if meta['split'] != split or meta['rows'] != [r['frame_id'] for r in rows] or any(meta[k] != audit[k] for k in ('manifest_sha256', 'inputs_sha256')) or meta['features_sha256'] != sha256(feature_path) or meta['weights_sha256'] != WEIGHTS_SHA or meta['revision'] != REVISION:
        raise ValueError('Transformer feature identity differs')
    with np.load(feature_path, allow_pickle=False) as a:
        x = a['features']
    if x.shape != (len(rows), 768) or not np.isfinite(x).all():
        raise ValueError('Invalid transformer feature matrix')
    return rows, x, meta


def feature_slice(x, feature):
    if feature not in FEATURES:
        raise ValueError('Unknown feature type')
    return x[:, :384] if feature == 'cls' else x


def train_head(x, rows, epochs, c_weight):
    import torch
    if c_weight not in C_WEIGHTS or any(r['split'] != 'train' for r in rows):
        raise ValueError('Unsupported C weighting or non-training rows')
    seed_all(581); base = hierarchical_weights(rows)
    mean = np.average(x, axis=0, weights=base).astype(np.float32)
    std = np.sqrt(np.average((x - mean)**2, axis=0, weights=base)).clip(.05).astype(np.float32)
    labels = torch.tensor([LABELS.index(r['chord']) for r in rows])
    weights = base * np.array([c_weight if r['chord'] == 'C' else 1 for r in rows], np.float32)
    weights *= len(rows) / weights.sum()
    weights = torch.from_numpy(weights); values = torch.from_numpy(((x-mean)/std).astype(np.float32))
    model = torch.nn.Linear(x.shape[1], 3); optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    generator = torch.Generator().manual_seed(581); states = {}
    for epoch in range(1, max(epochs) + 1):
        order = torch.randperm(len(rows), generator=generator)
        for start in range(0, len(rows), 16):
            ids = order[start:start+16]; optimizer.zero_grad(set_to_none=True)
            loss = (torch.nn.functional.cross_entropy(model(values[ids]), labels[ids], reduction='none') * weights[ids]).mean()
            loss.backward(); optimizer.step()
        if epoch in epochs:
            states[epoch] = {'mean': mean, 'std': std, 'weight': model.weight.detach().numpy().copy(), 'bias': model.bias.detach().numpy().copy()}
    return states


def reference_predictions(rows, cv=False):
    path = OLD / ('chord_fit/cv_predictions.csv' if cv else 'score/predictions.csv')
    selected = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            if r['variant'] != 'pooled_rgb' or cv and int(r['epoch']) != 20:
                continue
            if r['frame_id'] in selected:
                raise ValueError('Duplicate reference prediction')
            selected[r['frame_id']] = r
    result = []
    for row in rows:
        r = selected[row['frame_id']]
        if (r['truth'] if cv else r['chord']) != row['chord'] or cv and (row['split'] != 'train' or r['fold'] != row['instructor_id']):
            raise ValueError('Reference prediction identity differs')
        p = np.array([float(r['p_'+c]) for c in LABELS])
        if not np.isfinite(p).all() or np.any(p < 0) or abs(p.sum() - 1) > 1e-5:
            raise ValueError('Invalid reference probabilities')
        result.append(p)
    return np.stack(result)


def choose(candidates, baseline):
    floor = baseline['hold']['correct_per_class']
    eligible = [c for c in candidates if all(c['metrics']['hold']['correct_per_class'][v] >= floor[v] for v in ('G','D'))]
    def rank(c):
        m = c['metrics']['hold']; correct = m['correct_per_class']
        return (correct['C'], m['macro_f1'], -c['epoch'], -c['c_weight'], -FEATURES.index(c['feature']), c['alpha'])
    selected = max(eligible, key=rank) if eligible else max(candidates, key=lambda c: (min(c['metrics']['hold']['correct_per_class'].values()), *rank(c)))
    return {**selected, 'cv_gd_guard_passed': bool(eligible)}


def write_csv(path, rows):
    with Path(path).open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def csv_digest_matches(path, digest):
    # Git normalizes these numeric CSVs to LF; preserve value identity across checkouts.
    lf = Path(path).read_bytes().replace(b'\r\n', b'\n')
    return digest in {hashlib.sha256(value).hexdigest() for value in (lf, lf.replace(b'\n', b'\r\n'))}


def fit(data, features, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    rows, x, meta = load_encoded(data, features, 'train')
    instructors = sorted({r['instructor_id'] for r in rows if r['corpus'] == 'tutorial'})
    if len(instructors) != 4:
        raise ValueError('Expected four training instructors')
    vi_all = [i for i, r in enumerate(rows) if r['corpus'] == 'tutorial']
    cv_rows = [rows[i] for i in vi_all]; baseline_p = reference_predictions(cv_rows, cv=True)
    baseline = grouped_metrics(cv_rows, baseline_p, np.ones(len(cv_rows), bool))
    output.mkdir(parents=True); candidates = []; records = []; started = time.perf_counter()
    for feature in FEATURES:
        z = feature_slice(x, feature)
        for c_weight in C_WEIGHTS:
            cv = {e: {} for e in EPOCHS}
            for person in instructors:
                ti = [i for i,r in enumerate(rows) if r['instructor_id'] != person]
                vi = [i for i,r in enumerate(rows) if r['instructor_id'] == person]
                states = train_head(z[ti], [rows[i] for i in ti], EPOCHS, c_weight)
                for epoch,state in states.items():
                    p = probabilities(z[vi], state)
                    cv[epoch].update(zip(vi, p))
            for epoch in EPOCHS:
                raw = np.stack([cv[epoch][i] for i in vi_all])
                for alpha in (1., .5):
                    p = alpha * raw + (1-alpha) * baseline_p
                    m = grouped_metrics(cv_rows, p, np.ones(len(p), bool))
                    candidate = {'feature': feature, 'c_weight': c_weight, 'epoch': epoch, 'alpha': alpha, 'metrics': m}
                    candidates.append(candidate)
                    records.extend({'feature':feature,'c_weight':c_weight,'epoch':epoch,'alpha':alpha,
                        'frame_id':r['frame_id'],'fold':r['instructor_id'],'truth':r['chord'],
                        **{f'p_{c}':float(v[j]) for j,c in enumerate(LABELS)}} for r,v in zip(cv_rows,p))
    chosen = {name:choose([c for c in candidates if c['alpha']==alpha],baseline) for name,alpha in [('transformer',1.),('blend',.5)]}
    primary = choose(list(chosen.values()), baseline)
    for name, c in chosen.items():
        state = train_head(feature_slice(x,c['feature']),rows,(c['epoch'],),c['c_weight'])[c['epoch']]
        metadata = {'architecture':'dinov2_vits14_frozen_head','labels':list(LABELS),'revision':REVISION,
            'encoder_sha256':WEIGHTS_SHA,'feature':c['feature'],'alpha':c['alpha'],'c_weight':c['c_weight'],
            'epoch':c['epoch'],'seed':581,'baseline_sha256':sha256(BASELINE),'features':meta,
            'reference_evaluation_sha256':sha256(OLD/'score/predictions.csv'),
            'selection':'Training-instructor CV C recall with G/D floor; no external forward/score during selection',
            'plan_sha256':sha256(PLAN),'code_sha256':{f:sha256(ROOT/f) for f in ('transformer_experiment.py','transformer_chords.py','ta_chords_experiment.py','supervised_model.py')}}
        np.savez_compressed(output/(name+'.npz'),**state,metadata=np.array(json.dumps(metadata)))
        c['checkpoint_sha256'] = sha256(output/(name+'.npz'))
        print(name,c['feature'],c['c_weight'],c['epoch'],'CV',c['metrics']['hold']['correct_per_class'],'GD guard',c['cv_gd_guard_passed'],flush=True)
    primary_name = 'transformer' if primary['alpha']==1. else 'blend'
    write_json(output/'selection.json',{'baseline_cv':baseline,'candidates':candidates,'chosen':chosen,
        'primary':primary_name,'seconds':time.perf_counter()-started,'reference_cv_sha256':sha256(OLD/'chord_fit/cv_predictions.csv')})
    write_csv(output/'cv_predictions.csv',records)


def nonregression(baseline, candidate):
    result = {}; passed = True
    for split,level in [('external','hold'),('secondary','frame'),('hf_test','frame')]:
        a = np.array(baseline[split][level]['confusion_matrix']); b = np.array(candidate[split][level]['confusion_matrix'])
        if not np.array_equal(a.sum(1),b.sum(1)):
            raise ValueError('Non-regression comparisons have different support')
        checks = {c:bool(b[i,i]>=a[i,i]) for i,c in enumerate(LABELS)}
        c_improved = bool(b[0,0]>a[0,0]) if split!='hf_test' else checks['C']
        ok = checks['G'] and checks['D'] and c_improved
        result[split] = {'baseline_correct':dict(zip(LABELS,a.diagonal().tolist())),
            'candidate_correct':dict(zip(LABELS,b.diagonal().tolist())),'gd_nonregression':checks['G'] and checks['D'],
            'c_target_passed':c_improved,'passed':ok};passed &= ok
    return {'passed':bool(passed),'splits':result,'limits':'Strict observed-development guard; not a population non-regression guarantee.'}


def score(data, features, fitted, output):
    output,fitted = Path(output),Path(fitted)
    if output.exists():
        raise FileExistsError(output)
    rows,x,feature_meta = load_encoded(data,features,'evaluation')
    baseline = reference_predictions(rows); methods = {'current':baseline}
    chosen = json.loads((fitted/'selection.json').read_text())
    for name in ('transformer','blend'):
        path=fitted/(name+'.npz')
        if sha256(path)!=chosen['chosen'][name]['checkpoint_sha256']:
            raise ValueError('Selected checkpoint changed')
        with np.load(path,allow_pickle=False) as a:
            state={k:a[k] for k in ('mean','std','weight','bias')};meta=json.loads(str(a['metadata']))
        if meta['features']['manifest_sha256']!=feature_meta['manifest_sha256'] or meta['baseline_sha256']!=sha256(BASELINE) or not csv_digest_matches(OLD/'score/predictions.csv',meta['reference_evaluation_sha256']):
            raise ValueError('Evaluation data differs from fit')
        raw=probabilities(feature_slice(x,meta['feature']),state)
        methods[name]=meta['alpha']*raw+(1-meta['alpha'])*baseline
    for i,c in enumerate(LABELS):methods['constant_'+c]=np.tile(np.eye(3)[i],(len(rows),1))
    metrics,records={},[]
    for name,p in methods.items():
        metrics[name]={}
        for split in sorted({r['split'] for r in rows}):
            ids=[i for i,r in enumerate(rows) if r['split']==split]
            metrics[name][split]=grouped_metrics([rows[i] for i in ids],p[ids],np.ones(len(ids),bool))
        records.extend({**{k:r[k] for k in ('frame_id','hold_id','instructor_id','chord','split')},'method':name,
            'prediction':LABELS[int(v.argmax())],**{f'p_{c}':float(v[j]) for j,c in enumerate(LABELS)}} for r,v in zip(rows,p))
    guards={name:nonregression(metrics['current'],metrics[name]) for name in ('transformer','blend')}
    output.mkdir(parents=True);write_json(output/'metrics.json',metrics);write_json(output/'guards.json',guards)
    write_csv(output/'predictions.csv',records)
    print(json.dumps({'primary':chosen['primary'],'guards':guards},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('encode');q.add_argument('--data',required=True);q.add_argument('--split',choices=('train','evaluation'),required=True);q.add_argument('--assets',default=str(ASSETS));q.add_argument('--output',required=True)
    q=sub.add_parser('fit');q.add_argument('--data',required=True);q.add_argument('--features',required=True);q.add_argument('--output',required=True)
    q=sub.add_parser('score');q.add_argument('--data',required=True);q.add_argument('--features',required=True);q.add_argument('--fit',required=True);q.add_argument('--output',required=True)
    a=p.parse_args()
    if a.command=='encode':encode(a.data,a.split,a.assets,a.output)
    elif a.command=='fit':fit(a.data,a.features,a.output)
    else:score(a.data,a.features,a.fit,a.output)
