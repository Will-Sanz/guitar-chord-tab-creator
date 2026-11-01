"""Verify the fixed V7 data addition and export its experimental training snapshot."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core import metrics
from online_experiment import LABELS, evaluate, extract
from predict import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    out = args.results
    if (out/'comparison.json').exists() or (out/'tutorial_edges_3instructors.npz').exists():
        raise FileExistsError('Choose a fresh benchmark result directory')
    before = json.loads((ROOT/'results/online_pilot_v5/metrics.json').read_text())
    after = json.loads((out/'metrics.json').read_text())
    old = json.loads((ROOT/'results/online_pilot_v5/sample_manifest.json').read_text())
    samples = json.loads((out/'sample_manifest.json').read_text())
    proof = json.loads((ROOT/'data/online_pilot/v7_preflight.json').read_text())
    for name, digest in proof['shared_code_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest
    assert after['protocol']['valid_for_evaluation'] is True
    assert samples[:len(old)] == old and len(old) == 112 and len(samples) == 148
    added = samples[len(old):]
    assert all(r['split']=='train' and r['creator_group']=='justin_sandercoe' for r in added)
    assert Counter(r['chord'] for r in added) == {'G':12,'C':12,'D':12}
    assert after['counts'] == {'train':108,'valid':40}
    assert after['k']==before['k']==3 and after['sample_hz']==before['sample_hz']==2
    assert after['protocol']['fixed_settings'] == before['protocol']['fixed_settings']
    for path, digest in before['source_sha256'].items():
        assert after['source_sha256'][path] == digest
    regenerated, features, _ = extract(after['protocol']['intervals'])
    assert regenerated == samples
    train = [i for i,r in enumerate(samples) if r['split']=='train']
    valid = [i for i,r in enumerate(samples) if r['split']=='valid']
    old_train = [i for i,r in enumerate(old) if r['split']=='train']
    controls = {}
    for name, x in features.items():
        for split, indices in [('train',old_train),('valid',valid)]:
            assert hashlib.sha256(x[indices].tobytes()).hexdigest() == proof['existing_feature_hashes'][name][split]['sha256']
        base_result, base_pred = evaluate(old, x[:len(old)])
        result, pred = evaluate(samples, x)
        assert base_result == before['results'][name] and result == after['results'][name]
        assert base_pred == proof['existing_validation_predictions'][name]
        controls[name] = {'before':base_result,'after':result}
    with (ROOT/'results/online_pilot_v5/predictions.csv').open() as stream:
        prior = list(csv.DictReader(stream))
    with (out/'predictions.csv').open() as stream:
        current = list(csv.DictReader(stream))
    changed=[]; fixed=0; regressed=0
    for a,b in zip(prior,current):
        assert {k:a[k] for k in ('video','source_group','seconds','chord')} == {k:b[k] for k in ('video','source_group','seconds','chord')}
        if a['tight_edges'] != b['tight_edges']:
            changed.append({**{k:b[k] for k in ('video','source_group','seconds','chord')},'before':a['tight_edges'],'after':b['tight_edges']})
        fixed += a['tight_edges']!=a['chord'] and b['tight_edges']==b['chord']
        regressed += a['tight_edges']==a['chord'] and b['tight_edges']!=b['chord']
    assert len(prior)==len(current)==40
    first=before['results']['tight_edges']; last=after['results']['tight_edges']
    per_class={}
    for i,label in enumerate(LABELS):
        n=sum(first['confusion_matrix'][i])
        assert n==sum(last['confusion_matrix'][i])
        per_class[label]={'total':n,'correct_before':first['confusion_matrix'][i][i],
                          'correct_after':last['confusion_matrix'][i][i],
                          'recall_before':first['confusion_matrix'][i][i]/n,
                          'recall_after':last['confusion_matrix'][i][i]/n}
    model=out/'tutorial_edges_3instructors.npz'
    labels=np.array([samples[i]['chord'] for i in train])
    np.savez_compressed(model,x=features['tight_edges'][train],y=labels,edge_weight=1.,k=3)
    x,y,w,k=load_model(model)
    np.testing.assert_array_equal(x,features['tight_edges'][train])
    np.testing.assert_array_equal(y,labels)
    assert w==1. and k==3 and Counter(y.tolist())=={'G':36,'C':36,'D':36}
    result={'primary_variant':'tight_edges','primary_metric':'macro_f1',
            'before':first,'after':last,'per_class_recall':per_class,
            'accuracy_change_percentage_points':100*(last['accuracy']-first['accuracy']),
            'macro_f1_change':last['macro_f1']-first['macro_f1'],
            'paired':{'errors_fixed':fixed,'new_errors':regressed,'changed_predictions':changed},
            'controls':controls,'constant_D':metrics([r['chord'] for r in samples if r['split']=='valid'],['D']*40,LABELS),
            'training_counts':{'before':72,'after':108,'new_instructor':36,'per_chord_after':36},
            'checks':'Old112 sample records, old train/validation descriptors, all baseline results, source hashes and shared code unchanged; all new rows train-only. Saved new metrics reproduced.',
            'experimental_model':str(model),'default_model_replaced':False,'reserved_data_used':False,
            'development_only':True}
    (out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('controls','before','after')},indent=2))


if __name__=='__main__':
    main()
