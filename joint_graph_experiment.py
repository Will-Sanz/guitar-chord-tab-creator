"""Source-balanced nonlinear classification of estimated finger-joint relationships."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from finger_fret_chords import metrics
from guifir_pose import ASSETS, JointEstimator
from supervised_model import ChordPredictor, prepare_rgb, sha256
from ta_chords_experiment import load_inputs

ROOT=Path('results/joint_graph_2026_11_09')
WORK=Path('scratch/joint_graph_20261109')
DATA=Path('scratch/ta_feedback_20261108/chord_data')
BASELINE='results/ta_feedback_2026_11_08/selected_rgb.pt'
LABELS=('C','G','D','unknown')
VARIANTS=('linear3','rbf3','rbf4')
SIZE=220


def save(path,obj):Path(path).write_text(json.dumps(obj,indent=2)+'\n')


def graph_features(points):
    p=np.asarray(points,float)
    if p.shape not in ((21,2),(21,3)) or not np.isfinite(p).all():raise ValueError('Expected21 finite xy joints')
    p=p[:,:2]-p[0,:2];scale=np.linalg.norm(p[9])
    if scale<1e-3:raise ValueError('Degenerate palm')
    p/=scale;ii,jj=np.triu_indices(21,1);dist=np.linalg.norm(p[ii]-p[jj],axis=1);bend=[]
    for start in (1,5,9,13,17):
        for j in (start+1,start+2):
            u,v=p[j-1]-p[j],p[j+1]-p[j];bend.append(np.dot(u,v)/max(np.linalg.norm(u)*np.linalg.norm(v),1e-6))
    return np.r_[dist,bend].clip(-16,16).astype(np.float32)


class Encoder:
    def __init__(self):self.joints=JointEstimator()
    def features(self,rgb):
        p=self.joints.predict(rgb)
        return (np.zeros(SIZE,np.float32),False) if p is None else (graph_features(p),True)


def encode(images,encoder,reference=None):
    values=[];available=[];rgb=[]
    for i,image in enumerate(images):
        x,ok=encoder.features(image);values.append(x);available.append(ok)
        if reference is not None:rgb.append(reference.predict_bgr(image[...,::-1].copy())[2])
        if i%200==0:print('encoded',i,'of',len(images),flush=True)
    return np.stack(values),np.array(available,bool),np.array(rgb)


def assets_check():
    source=json.loads(Path('results/guifir_geometry_2026_11_09/pretrained_assets.json').read_text())
    for a in source['assets']:
        if sha256(ASSETS/a['model_file'])!=a['model_sha256']:raise ValueError('Joint asset changed')


def photo(row):
    from PIL import Image
    p=Path('scratch/finger_fret_20261108')/('albert_extra'if row.get('raw_pack')=='supplemental'else'albert_data')/row['image']
    if sha256(p)!=row['image_sha256']:raise ValueError('Public photo changed')
    image=Image.open(p).convert('RGB');x0,y0,x1,y1=row['crop']
    if not(0<=x0<x1<=image.width and 0<=y0<y1<=image.height):raise ValueError('Invalid source crop')
    return prepare_rgb(np.asarray(image.crop((x0,y0,x1,y1)))[...,::-1].copy())


def labeled_photos(rows):return [r for r in rows if r['split']=='train'and isinstance(r['chord'],str)and r['chord']and r['chord']!='unknown']


def prepare():
    import torch
    if (WORK/'features.npz').exists():raise FileExistsError('Retain first graph feature preparation')
    assets_check();torch.set_num_threads(2);cv2.setNumThreads(2);encoder=Encoder();reference=ChordPredictor(BASELINE)
    allrows=json.loads(Path('results/finger_fret_full_2026_11_08/manifest.json').read_text());valid=[r for r in allrows if r['split']=='valid'];vimages=np.stack([photo(r)for r in valid]);vhash={hashlib.sha256(i.tobytes()).hexdigest()for i in vimages}
    rows,images,audit=load_inputs(DATA,'train');ids=[i for i,r in enumerate(rows)if r['view']==0];rows=[rows[i]for i in ids];images=list(images[ids]);assert len(rows)==1058
    extra=labeled_photos(allrows);assert len(extra)==468 and sum(r['chord']not in LABELS[:3]for r in extra)==313
    for r in extra:
        identity='albert:'+r.get('raw_pack','original')+':'+r['image'];images.append(photo(r));rows.append({'chord':r['chord']if r['chord']in LABELS[:3]else'unknown','corpus':'albert','instructor_id':'unknown_public_person','group':r['scene_group'],'hold_id':identity,'frame_id':identity,'split':'train'})
    by_hash=defaultdict(list)
    for i,image in enumerate(images):by_hash[hashlib.sha256(image.tobytes()).hexdigest()].append(i)
    keep=[];excluded=duplicates=conflicts=0
    for digest,ids in by_hash.items():
        if digest in vhash:excluded+=len(ids)
        elif len({rows[i]['chord']for i in ids})>1:conflicts+=len(ids)
        else:keep.append(ids[0]);duplicates+=len(ids)-1
    keep.sort();rows=[rows[i]for i in keep];images=np.stack([images[i]for i in keep])
    train,ok,_=encode(images,encoder);vx,vok,rgb=encode(vimages,encoder,reference);truth=np.array([LABELS.index(r['chord'])if r['chord']in LABELS else 3 for r in valid]);assert [int(np.sum((truth==i)&(rgb.argmax(1)==i)))for i in range(3)]==[5,2,8]
    WORK.mkdir(parents=True,exist_ok=True);np.savez_compressed(WORK/'features.npz',train=train,train_available=ok,validation=vx,validation_available=vok,validation_rgb=rgb,validation_truth=truth)
    save(WORK/'rows.json',{'train':rows,'valid':[{'chord':LABELS[int(y)],'id':r['image']}for r,y in zip(valid,truth)]})
    result={'original_chord_fields':1058,'candidate_extra_known_fields':155,'candidate_negative_fields':313,'missing_chord_labels_excluded':42,'native_training_fields':len(rows),'usable_training_fields':int(ok.sum()),'class_counts':dict(Counter(r['chord']for r in rows)),'usable_class_counts':dict(Counter(r['chord']for r,a in zip(rows,ok)if a)),'validation_fields':len(valid),'usable_validation_fields':int(vok.sum()),'exact_validation_pixel_overlaps_excluded':excluded,'same_label_training_duplicates_removed':duplicates,'contradictory_training_inputs_excluded':conflicts,'ta_data':{k:audit[k]for k in ('manifest_sha256','inputs_sha256')},'public_manifest_sha256':sha256('results/finger_fret_full_2026_11_08/manifest.json'),'feature_cache_sha256':sha256(WORK/'features.npz'),'private_rows_sha256':sha256(WORK/'rows.json'),'feature_size':SIZE,'assets':{str(p):sha256(p)for p in ASSETS.glob('*.onnx')},'limits':'Predicted joints, provisional chord labels, unresolved public person/near-duplicate overlap. Unknown negatives are other chords, not hand-removal/transition supervision. No verified physical contacts.'}
    save(ROOT/'data_audit.json',result);print(json.dumps(result),flush=True)


def weights(rows):
    counts=Counter((r['chord'],r['corpus'],r['instructor_id'],r['group'])for r in rows);corpora=defaultdict(set);groups=defaultdict(set)
    for c,source,person,g in counts:corpora[c].add(source);groups[c,source].add((person,g))
    return np.array([len(rows)/(len(corpora)*len(corpora[r['chord']])*len(groups[r['chord'],r['corpus']])*counts[r['chord'],r['corpus'],r['instructor_id'],r['group']])for r in rows])


def distance(a,b):return np.maximum((a*a).sum(1)[:,None]+(b*b).sum(1)[None]-2*a@b.T,0)/a.shape[1]


def fit_state(x,rows,kind,gamma,regularization):
    from scipy.linalg import cho_factor,cho_solve
    w=weights(rows);mean=np.average(x,axis=0,weights=w);std=np.sqrt(np.average((x-mean)**2,axis=0,weights=w)).clip(.05);z=((x-mean)/std).clip(-12,12).astype(np.float64);y=np.eye(4 if kind=='rbf4'else 3)[[LABELS.index(r['chord'])for r in rows]]
    state={'mean':mean,'std':std,'gamma':np.array(gamma),'classes':np.array(y.shape[1]),'regularization':np.array(regularization),'kind':np.array(kind)}
    if kind=='linear3':
        design=np.c_[z,np.ones(len(z))];matrix=design.T@(w[:,None]*design)+np.diag([regularization]*SIZE+[0]);state['coef']=cho_solve(cho_factor(matrix,lower=True),design.T@(w[:,None]*y))
    else:
        kernel=np.exp(-gamma*distance(z,z));kernel.flat[::len(z)+1]+=regularization/w;state['centers']=z;state['coef']=cho_solve(cho_factor(kernel,lower=True),y)
    if any(not np.isfinite(v).all()for k,v in state.items()if k!='kind'):raise ValueError('Nonfinite model')
    return state


def predict(x,state,available=None):
    x=np.asarray(x)
    if x.ndim!=2 or x.shape[1]!=SIZE or not np.isfinite(x).all():raise ValueError('Invalid graph features')
    z=((x-state['mean'])/state['std']).clip(-12,12)
    scores=(np.c_[z,np.ones(len(z))]if str(state['kind'])=='linear3'else np.exp(-float(state['gamma'])*distance(z,state['centers'])))@state['coef'];p=np.maximum(scores,0);zero=p.sum(1)==0;p[zero]=1;p/=p.sum(1,keepdims=True)
    if p.shape[1]==3:p=np.c_[p,np.zeros(len(p))]
    if available is not None:p[~np.asarray(available,bool)]=[0,0,0,1]
    return p


def calls(p):
    q=p.argmax(1);q[p.max(1)<.4]=3;return q


def load_state(path):
    with np.load(path,allow_pickle=False)as z:s={k:z[k]for k in z.files}
    kind=str(s['kind']);classes=4 if kind=='rbf4'else 3
    if kind not in VARIANTS or any(not np.isfinite(v).all()for k,v in s.items()if k!='kind') or s['mean'].shape!=(SIZE,)or s['std'].shape!=(SIZE,)or np.any(s['std']<=0)or int(s['classes'])!=classes:raise ValueError('Invalid graph model')
    if kind=='linear3':expected=(SIZE+1,classes)
    else:
        if s['centers'].ndim!=2 or s['centers'].shape[1]!=SIZE or float(s['gamma'])<=0:raise ValueError('Invalid graph kernel')
        expected=(len(s['centers']),classes)
    if s['coef'].shape!=expected:raise ValueError('Invalid graph coefficients')
    return s


def hold_metrics(rows,p):
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['hold_id']].append(i)
    truth=[LABELS.index(rows[ids[0]]['chord'])for ids in groups.values()];prob=np.stack([p[ids].mean(0)for ids in groups.values()])
    return metrics(truth,calls(prob))


def fit():
    if (ROOT/'selection.json').exists():raise FileExistsError('Retain first fitted graph models')
    audit=json.loads((ROOT/'data_audit.json').read_text())
    if sha256(WORK/'features.npz')!=audit['feature_cache_sha256']or sha256(WORK/'rows.json')!=audit['private_rows_sha256']:raise ValueError('Graph inputs changed')
    rows=json.loads((WORK/'rows.json').read_text())['train']
    with np.load(WORK/'features.npz',allow_pickle=False)as z:cache={k:z[k]for k in z.files}
    x,ok=cache['train'],cache['train_available'];valid=cache['validation'];vok=cache['validation_available'];rgb=cache['validation_rgb'];truth=cache['validation_truth'];baseline=rgb.argmax(1)
    people=sorted({r['instructor_id']for r in rows if r['corpus']=='tutorial'});assert len(people)==4;selection={};ledger={};started=time.perf_counter()
    for kind in VARIANTS:
        candidates=[];masks=np.array([kind=='rbf4'or r['chord']in LABELS[:3]for r in rows]);held_ids=np.array([i for i,r in enumerate(rows)if r['corpus']=='tutorial']);held_rows=[rows[i]for i in held_ids];assert len(held_ids)==102
        for gamma in ((0.,)if kind=='linear3'else(.25,1.,4.)):
            for regularization in (.01,.1,1.):
                cp=np.zeros((len(rows),4))
                for person in people:
                    train_ids=[i for i,r in enumerate(rows)if masks[i]and ok[i]and not(r['corpus']=='tutorial'and r['instructor_id']==person)];vi=[i for i,r in enumerate(rows)if r['corpus']=='tutorial'and r['instructor_id']==person]
                    state=fit_state(x[train_ids],[rows[i]for i in train_ids],kind,gamma,regularization);cp[vi]=predict(x[vi],state,ok[vi])
                score=hold_metrics(held_rows,cp[held_ids]);guard=score['per_class']['G']['correct']>=9 and score['per_class']['D']['correct']>=13
                candidates.append({'gamma':gamma,'regularization':regularization,'cv':score,'G_D_cv_guard':guard});print(json.dumps({'variant':kind,**candidates[-1],'elapsed':time.perf_counter()-started}),flush=True)
        eligible=[c for c in candidates if c['G_D_cv_guard']];chosen=max(eligible or candidates,key=lambda c:(c['cv']['per_class']['C']['correct'],c['cv']['target_macro_f1'],c['regularization'],-c['gamma']))
        ids=[i for i,r in enumerate(rows)if masks[i]and ok[i]];state=fit_state(x[ids],[rows[i]for i in ids],kind,chosen['gamma'],chosen['regularization']);np.savez_compressed(ROOT/(kind+'.npz'),**state);p=predict(valid,state,vok);records=[]
        for threshold in (.4,.5,.6,.7,.8,.9,.95,.99,1.01):
            combined,use=rescue(rgb,p,vok,threshold);out=combined.argmax(1);guard=not np.any(np.isin(truth,[1,2])&(baseline==truth)&(out!=truth));records.append({'threshold':threshold,'preserves_every_correct_G_D':bool(guard),'C_gain':int(np.sum((truth==0)&(out==0))-np.sum((truth==0)&(baseline==0))),'overrides':int(use.sum()),'validation':metrics(truth,out)})
        chosen_threshold=max((r for r in records if r['preserves_every_correct_G_D']),key=lambda r:(r['C_gain'],-r['overrides'],r['threshold']))
        if chosen_threshold['C_gain']==0:chosen_threshold=next(r for r in records if r['threshold']==1.01)
        combined,use=rescue(rgb,p,vok,chosen_threshold['threshold']);selection[kind]={'cv_candidates':candidates,'selected_cv':chosen,'cv_has_eligible_candidate':bool(eligible),'training_usable':len(ids),'model_sha256':sha256(ROOT/(kind+'.npz')),'threshold_candidates':records,'selected':chosen_threshold,'raw_validation':metrics(truth,calls(p))}
        ledger[kind]=[{'truth':int(y),'available':bool(a),'baseline_probabilities':b.tolist(),'probabilities':q.tolist(),'combined_probabilities':s.tolist(),'rescue':bool(u)}for y,a,b,q,s,u in zip(truth,vok,rgb,p,combined,use)]
    save(ROOT/'selection.json',{'primary':'rbf4','variants':selection,'new_143_scores_inspected':False,'fit_seconds':time.perf_counter()-started,'code_sha256':sha256(__file__)});save(ROOT/'validation_predictions.json',ledger)


def rescue(rgb,p,available,threshold):
    out=rgb.copy();use=np.asarray(available,bool)&(rgb.argmax(1)!=0)&(p.argmax(1)==0)&(p[:,0]>=threshold);out[use]=[1,0,0];return out,use


def summarize(rows,p,ok,rgb,threshold):
    out,use=rescue(rgb,p,ok,threshold);ledger=[{'frame_id':r['frame_id'],'hold_id':r['hold_id'],'split':r['split'],'truth':LABELS.index(r['chord']),'available':bool(a),'raw_probabilities':q.tolist(),'rgb_probabilities':b.tolist(),'combined_probabilities':v.tolist(),'raw':int(g),'baseline':int(z),'prediction':int(c),'rescue':bool(u)}for r,a,q,b,v,g,z,c,u in zip(rows,ok,p,rgb,out,calls(p),rgb.argmax(1),out.argmax(1),use)];parts={};holds=[]
    for split in sorted({r['split']for r in rows}):
        sub=[r for r in ledger if r['split']==split];part={'frames':len(sub),'available':sum(r['available']for r in sub),'frame':{k:metrics([r['truth']for r in sub],[r[k]for r in sub])for k in ('baseline','raw','prediction')}}
        if split=='external':
            for hid in sorted({r['hold_id']for r in sub}):
                pair=[r for r in sub if r['hold_id']==hid];assert len(pair)==2
                h={'hold_id':hid,'truth':pair[0]['truth']}
                for k,field in [('baseline','rgb_probabilities'),('raw','raw_probabilities'),('prediction','combined_probabilities')]:
                    q=np.mean([r[field]for r in pair],0);h[k]=int(calls(q[None])[0])if k=='raw'else int(q.argmax())
                holds.append(h)
            part['hold']={k:metrics([r['truth']for r in holds],[r[k]for r in holds])for k in ('baseline','raw','prediction')}
        parts[split]=part
    guarded=all(parts[s][u]['prediction']['per_class'][c]['correct']>=parts[s][u]['baseline']['per_class'][c]['correct']for s,u in [('external','hold'),('secondary','frame'),('hf_test','frame')]for c in ('G','D'));raw_guard=all(parts[s][u]['raw']['per_class'][c]['correct']>=parts[s][u]['baseline']['per_class'][c]['correct']for s,u in [('external','hold'),('secondary','frame'),('hf_test','frame')]for c in ('G','D'))
    improved=parts['external']['hold']['prediction']['per_class']['C']['correct']>1
    return {'partitions':parts,'combined_G_D_preserved':guarded,'raw_G_D_preserved':raw_guard,'combined_tutorial_C_improved':improved},ledger,holds


def score():
    import torch
    if (ROOT/'reused_results.json').exists():raise FileExistsError('Retain first frozen graph comparison')
    frozen=json.loads((ROOT/'evaluation_freeze.json').read_text())
    if any(sha256(p)!=v for p,v in frozen['files'].items()):raise ValueError('Frozen graph runtime changed')
    assets_check();torch.set_num_threads(4);cv2.setNumThreads(2);encoder=Encoder();reference=ChordPredictor(BASELINE);rows,images,audit=load_inputs(DATA,'evaluation');assert len(rows)==143
    x,ok,rgb=encode(images,encoder,reference);selection=json.loads((ROOT/'selection.json').read_text());results={};ledgers={};holds={};states={}
    for kind in VARIANTS:
        state=load_state(ROOT/(kind+'.npz'))
        states[kind]=state;p=predict(x,state,ok);threshold=selection['variants'][kind]['selected']['threshold'];r,l,h=summarize(rows,p,ok,rgb,threshold);r['candidate_passes_combined_gate']=bool(r['combined_G_D_preserved']and r['combined_tutorial_C_improved']and selection['variants'][kind]['selected']['C_gain']>0);results[kind]=r;ledgers[kind]=l;holds[kind]=h
    for result in results.values():
        for split,unit,expected in [('external','hold',[1,9,10]),('secondary','frame',[0,11,14]),('hf_test','frame',[12,7,11])]:assert [result['partitions'][split][unit]['baseline']['per_class'][c]['correct']for c in LABELS[:3]]==expected
    save(ROOT/'reused_results.json',{'primary':'rbf4','variants':results,'default_changed':False,'data_audit':{k:audit[k]for k in ('manifest_sha256','inputs_sha256')},'warning':'Exposed development footage, predicted joints, no verified physical contact mapping or new-player claim.'});save(ROOT/'reused_predictions.json',ledgers);save(ROOT/'tutorial_hold_predictions.json',holds)
    ids=np.flatnonzero(ok)[:10];assert len(ids)==10;raw=[];combined=[];rgb_only=[];threshold=selection['variants']['rbf4']['selected']['threshold']
    for mode,target in [('raw',raw),('combined',combined),('rgb',rgb_only)]:
        for i in range(110):
            image=images[ids[i%10]];start=time.perf_counter()
            if mode!='rgb':features,available=encoder.features(image);p=predict(features[None],states['rbf4'],np.array([available]))
            if mode!='raw':_,_,b=reference.predict_bgr(image[...,::-1].copy())
            if mode=='combined':rescue(b[None],p,np.array([available]),threshold)
            elapsed=(time.perf_counter()-start)*1000
            if i>=10:target.append(elapsed)
    save(ROOT/'latency.json',{**{name:{'median_ms':float(np.median(v)),'p95_ms':float(np.percentile(v,95))}for name,v in [('joint_graph_raw',raw),('combined',combined),('rgb',rgb_only)]},'warmup':10,'iterations':100,'fields':10,'torch_threads':4,'opencv_threads':2,'ort_threads':2,'scope':'Joint detector+21 joints+graph+primary classifier; combined addsRGB+Crescue. No capture,setup,smoothing or physical contact calibration.'});print(json.dumps({k:{x:v[x]for x in ['combined_G_D_preserved','raw_G_D_preserved','combined_tutorial_C_improved','candidate_passes_combined_gate']}for k,v in results.items()}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','fit','score']);args=p.parse_args();{'prepare':prepare,'fit':fit,'score':score}[args.command]()
