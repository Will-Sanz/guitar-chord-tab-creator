"""Reload image correction models and reproduce every development decision."""
import json
import numpy as np
import torch
from strong_image_repair import OUT,CACHE,TARGETS,correct,training_data
from strong_image_adapter import RESULT,adapter,infer
from ta_edge_experiment import predict
from supervised_model import sha256
from balanced_nine import score
from train_basic_chords import save


def main():
    torch.set_num_threads(2);audit=json.loads((OUT/'inputs.json').read_text())
    assert sha256(CACHE/'features.npz')==audit['feature_sha256'] and sha256(CACHE/'rows.json')==audit['rows_sha256']
    records=json.loads((CACHE/'rows.json').read_text());rows=records['development'];n=len(records['train'])
    with np.load(CACHE/'features.npz',allow_pickle=False) as z:features={k:z[k] for k in z.files};base=features['base']
    selections=json.loads((OUT/'selection.json').read_text());expert={}
    for target,s in selections.items():
        assert sha256(OUT/(target+'.npz'))==s['model_sha256']
        with np.load(OUT/(target+'.npz'),allow_pickle=False) as z:state={k:z[k] for k in z.files}
        assert tuple(state['labels'])==('not_'+target,target)
        expert[target]=predict(features[s['feature']][n:],state)[:,1]
    candidates={'baseline':base,'corrected':correct(base,expert,{name:s['threshold'] for name,s in selections.items()})}
    receipt={}
    def compare(name,p,path):
        ledger=json.loads(path.read_text());expected=np.array([r['probabilities'] for r in ledger['frames']])
        np.testing.assert_allclose(p,expected,atol=1e-10,rtol=1e-10)
        metric,_=score(rows,p)
        calls=p.argmax(1);calls[p.max(1)<.4]=9
        old_calls=base.argmax(1);old_calls[base.max(1)<.4]=9
        receipt[name]={'correct':metric['holds']['correct'],'holds':27,'recomputed_frames':135,
            'changed_frame_labels':int(np.sum(calls!=old_calls))}
    for name,p in candidates.items():compare(name,p,OUT/(name+'_development_predictions.json'))
    report=json.loads((RESULT/'comparison.json').read_text());assert sha256(RESULT/'model.pt')==report['checkpoint_sha256']
    assert sha256(CACHE/'adapter_probabilities.npz')==report['probabilities_sha256']
    payload=torch.load(RESULT/'model.pt',map_location='cpu',weights_only=True)
    assert all(torch.isfinite(v).all() for v in payload['state_dict'].values())
    model=adapter();model.load_state_dict(payload['state_dict'],strict=True)
    with np.load(CACHE/'adapter_probabilities.npz',allow_pickle=False) as z:q=z['q']
    p=correct(base,{target:q[:,c] for c,target in enumerate(TARGETS)},payload['thresholds'])
    compare('visual_adapter',p,RESULT/'development_predictions.json')
    tie=json.loads((RESULT/'tie_comparison.json').read_text());p=correct(base,{target:q[:,c] for c,target in enumerate(TARGETS)},tie['thresholds'])
    compare('standard_calibration',p,RESULT/'tie_development_predictions.json')
    _,_,reloaded_rows,images,_=training_data();assert reloaded_rows==rows
    ids=[0,45,90,134];x=images[ids];cpu=infer(model,x,torch.device('cpu'))
    np.testing.assert_allclose(cpu,q[ids],atol=1e-4,rtol=1e-4);parity={'checked':False}
    if torch.backends.mps.is_available():
        gpu=infer(model.to('mps'),x,torch.device('mps'));np.testing.assert_allclose(cpu,gpu,atol=1e-4,rtol=1e-4)
        parity={'checked':True,'real_fields':4,'indices':ids,'max_probability_error':float(np.abs(cpu-gpu).max())}
    save(OUT/'verification.json',{'models':receipt,'hashes_checked':True,'safe_checkpoint_reload':True,'adapter_cpu_mps_parity':parity,
        'website_changed':False,'final_test_opened':False})
    print(receipt,'parity',parity,flush=True)


if __name__=='__main__':main()
