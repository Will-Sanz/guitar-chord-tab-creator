"""Frozen strongest ConvNeXt with narrowly gated RGB confusion corrections."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from scipy.linalg import cho_factor,cho_solve
from nine_goal_spatial import dataset
from nine_goal_train import network,WORK
from nine_joint_specialists import ROOT
from nine_chord_followup import LABELS,probabilities
from joint_graph_experiment import weights,distance
from ta_edge_experiment import predict
from balanced_nine import score,selfcheck
from supervised_model import normalized,sha256
from train_basic_chords import save

OUT=ROOT/'strong_image_repair_2026_11_12'
CACHE=Path('scratch/strong_image_repair_20261112')
PARENT=ROOT/'convnext_aligned/selected.pt'
TARGETS=('F','Dm')


def correct(base,expert,thresholds):
    base=np.asarray(base,float)
    if base.ndim!=2 or base.shape[1]!=10 or not np.isfinite(base).all() or (base<0).any():raise ValueError('Expected finite chord probabilities')
    np.testing.assert_allclose(base.sum(1),1,atol=1e-5)
    result=base.copy(); original=base.argmax(1)
    for target,allowed in [('F',(1,)),('Dm',(2,8))]:
        q=np.asarray(expert[target],float); threshold=thresholds[target]
        if q.shape!=(len(base),) or not np.isfinite(q).all() or (q<0).any() or (q>1).any() or not .5<=threshold<=1.01:raise ValueError('Invalid expert probabilities/threshold')
        use=np.isin(original,allowed)&(q>=threshold); ids=np.flatnonzero(use); c=LABELS.index(target)
        if len(ids):
            remainder=base[ids].copy();remainder[:,c]=0
            remainder*=((1-q[ids])/remainder.sum(1))[:,None];remainder[:,c]=q[ids]
            result[ids]=remainder
    return result


def fit_binary(x,rows,target):
    y=np.array([r['chord']==target for r in rows]); w=weights(rows)
    for group in (False,True):w[y==group]*=len(rows)/(2*w[y==group].sum())
    mean=np.average(x,axis=0,weights=w);std=np.sqrt(np.average((x-mean)**2,axis=0,weights=w)).clip(.05)
    z=((x-mean)/std).clip(-12,12); k=np.exp(-distance(z,z));k.flat[::len(k)+1]+=1/w
    coef=cho_solve(cho_factor(k,lower=True),np.eye(2)[y.astype(int)])
    return {'mean':mean,'std':std,'centers':z,'coef':coef,'gamma':np.array(1.),'regularization':np.array(1.),'labels':np.array(['not_'+target,target])}


def training_data():
    rows,images,validation,vimages=dataset(); files={}
    for prefix,input_key in [('andy_F','inputs_sha256'),('minor_F','input_sha256')]:
        receipt=json.loads((ROOT/(prefix+'_freeze.json')).read_text());review=json.loads((ROOT/(prefix+'_review.json')).read_text())
        cache=WORK/(prefix+'_inputs.npz');rowfile=WORK/(prefix+'_rows.json')
        assert review.get('admitted',review.get('admitted_for_training')) and sha256(cache)==receipt[input_key] and sha256(rowfile)==receipt['rows_sha256']
        extra=json.loads(rowfile.read_text());ids=review.get('admitted_indices',list(range(len(extra))))
        with np.load(cache,allow_pickle=False) as z:images=np.concatenate([images,z['images'][ids]])
        rows.extend(extra[i] for i in ids);files[str(cache)]=sha256(cache);files[str(rowfile)]=sha256(rowfile)
    assert len(rows)==len(images)==3131
    return rows,images,validation,vimages,files


def prepare():
    OUT.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True)
    if (OUT/'inputs.json').exists():raise FileExistsError('Preserve first preparation')
    torch.set_num_threads(2);started=time.monotonic()
    rows,images,validation,vimages,files=training_data()
    assert sha256(PARENT)==json.loads((PARENT.parent/'freeze.json').read_text())['selected_sha256']
    payload=torch.load(PARENT,map_location='cpu',weights_only=True);assert tuple(payload['metadata']['labels'])==LABELS
    model=network();model.load_state_dict(payload['state_dict'],strict=True);model.eval()
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');model.to(device)
    features={'global':[],'spatial':[]};fields=np.concatenate([images,vimages])
    with torch.inference_mode():
        for start in range(0,len(fields),16):
            f=model.features(torch.from_numpy(normalized(fields[start:start+16])).to(device))
            features['global'].append(model.classifier[:-1](model.avgpool(f)).cpu().numpy())
            # MPS cannot pool a7x7 grid to2x2; this small frozen map is cheap on CPU.
            features['spatial'].append(torch.nn.functional.adaptive_avg_pool2d(f.cpu(),(2,2)).flatten(1).numpy())
    features={k:np.concatenate(v) for k,v in features.items()}
    aligned=WORK/'aligned_inputs.npz';assert sha256(aligned)==json.loads((ROOT/'alignment.json').read_text())['cache_sha256']
    with np.load(aligned,allow_pickle=False) as z:control_images=z['images'][int(z['training_fields']):]
    base=probabilities(model,control_images,device)
    expected=json.loads((PARENT.parent/'selected_validation.json').read_text())
    np.testing.assert_allclose(base,np.array([r['probabilities'] for r in expected['predictions']['frames']]),atol=1e-5,rtol=1e-5)
    assert score(validation,base)[0]['holds']['correct']==17
    np.savez_compressed(CACHE/'features.npz',**features,base=base);save(CACHE/'rows.json',{'train':rows,'development':validation})
    save(OUT/'inputs.json',{'checkpoint_sha256':sha256(PARENT),'feature_sha256':sha256(CACHE/'features.npz'),'rows_sha256':sha256(CACHE/'rows.json'),
        'training_fields':3131,'development_fields':135,'development_holds':27,'baseline_correct':17,'native_dataset_helper':'nine_goal_spatial.dataset + reviewed AndyF/minorF',
        'additional_inputs':files,'code_sha256':sha256(__file__),'seconds':time.monotonic()-started,
        'limits':'Frozen backbone already trained on some training-side held creators; folds select correction heads only, not a fully unseen-person backbone test. Anonymous photo people unresolved; no new media/labels.'})
    print('Prepared3131fields;strong17/27 reproduced;seconds',round(time.monotonic()-started),flush=True)


def detector_score(rows,q,target,threshold):
    p=np.zeros((len(rows),10));c=LABELS.index(target);p[:,c]=q
    # Diagnostic binary calls: all other mass is unknown, never a guessed chord.
    p[:,9]=1-q;_,ledger=score(rows,p)
    tp=fp=positive=negative=0
    for hold in ledger['holds']:
        called=hold['probabilities'][c]>=threshold;truth=hold['truth']==target
        tp+=int(called and truth);fp+=int(called and not truth);positive+=int(truth);negative+=int(not truth)
    return {'true_positives':tp,'false_positives':fp,'positive_holds':positive,'negative_holds':negative}


def fit():
    if (OUT/'declaration.json').exists():raise FileExistsError('Preserve first correction run')
    selfcheck();audit=json.loads((OUT/'inputs.json').read_text())
    assert sha256(CACHE/'features.npz')==audit['feature_sha256'] and sha256(CACHE/'rows.json')==audit['rows_sha256']
    records=json.loads((CACHE/'rows.json').read_text());rows=records['train'];validation=records['development'];n=len(rows)
    with np.load(CACHE/'features.npz',allow_pickle=False) as z:features={k:z[k] for k in ('global','spatial')};base=z['base']
    # Known-creator cohort is identified by exact reviewed capture IDs, not filenames.
    cohort=json.loads(Path('scratch/nine_specialists_20261112/rows.json').read_text());people=sorted({r['instructor_id'] for r in cohort})
    ids=np.array([i for i,r in enumerate(rows) if r['instructor_id'] in people]);cv_rows=[rows[i] for i in ids]
    for r in cv_rows:r.update(benchmark='training_cv',hold_id=r.get('hold_id',r['group']))
    assert len(ids)==477 and len(people)==6
    person=np.array([r['instructor_id'] for r in rows]);thresholds=(.5,.7,.85,1.01)
    save(OUT/'declaration.json',{'targets':TARGETS,'features':list(features),'gamma':1,'ridge':1,'thresholds':thresholds,
        'selection':'Per target: require zero false-positive non-target holds in whole-known-creator head OOF predictions; maximize target recall, then higher threshold, global feature on tie. Threshold1.01 disables.',
        'routing':'Only original strong-model C may become F; only original D/F may become Dm. Original base decisions define gates, so corrections cannot cascade.',
        'backbone_frozen':True,'development_selection':False,'code_sha256':sha256(__file__),'input_sha256':audit['feature_sha256'],
        'limits':audit['limits'],'paid_compute':False})
    started=time.monotonic(); selections={};models={};chosen_prob={}
    for target in TARGETS:
        best=None;trials=[]
        for name,all_x in features.items():
            q=np.zeros(len(ids))
            for held in people:
                ti=np.flatnonzero(person!=held);vi=np.flatnonzero(person[ids]==held)
                state=fit_binary(all_x[ti],[rows[i] for i in ti],target);q[vi]=predict(all_x[ids[vi]],state)[:,1]
            for threshold in thresholds:
                metric=detector_score(cv_rows,q,target,threshold);key=(metric['false_positives']==0,metric['true_positives'] if metric['false_positives']==0 else -metric['false_positives'],threshold,name=='global')
                trials.append({'feature':name,'threshold':threshold,**metric})
                if best is None or key>best[0]:best=(key,name,threshold,q.copy(),metric)
        _,name,threshold,q,metric=best;state=fit_binary(features[name][:n],rows,target);np.savez_compressed(OUT/(target+'.npz'),**state)
        selections[target]={'feature':name,'threshold':threshold,'metric':metric,'trials':trials,'model_sha256':sha256(OUT/(target+'.npz'))}
        models[target]=state;chosen_prob[target]=predict(features[name][n:],state)[:,1]
        save(OUT/(target+'_cv_probabilities.json'),[{'hold_id':r['hold_id'],'seconds':r['seconds'],'truth':r['chord'],'probability':float(v)} for r,v in zip(cv_rows,q)])
        print(target,'selected',name,threshold,metric,flush=True)
    save(OUT/'selection.json',selections)
    p=correct(base,chosen_prob,{name:s['threshold'] for name,s in selections.items()})
    results={}
    for name,values in [('baseline',base),('corrected',p)]:
        metric,ledger=score(validation,values);results[name]=metric;save(OUT/(name+'_development_predictions.json'),ledger)
    np.savez_compressed(CACHE/'expert_probabilities.npz',**chosen_prob)
    save(OUT/'comparison.json',{'results':results,'seconds':time.monotonic()-started,'expert_probabilities_sha256':sha256(CACHE/'expert_probabilities.npz'),'website_changed':False,'final_test_opened':False})
    print({name:m['holds']['correct'] for name,m in results.items()},'/27',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('prepare','fit'));args=parser.parse_args()
    {'prepare':prepare,'fit':fit}[args.command]()
