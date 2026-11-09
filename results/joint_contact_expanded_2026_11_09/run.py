"""Freeze a geometry/contact C rescue on validation, then compare reused footage."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from joint_contact_model import Predictor
from supervised_model import ChordPredictor,sha256,LABELS,prepare_rgb
from ta_chords_experiment import load_inputs,probabilities
from transformer_experiment import train_head
from finger_fret_chords import metrics
from vision import make_detector

ROOT=Path(__file__).resolve().parent
DATA='scratch/ta_feedback_20261108/chord_data'
BASELINE='results/ta_feedback_2026_11_08/selected_rgb.pt'


def save(name,data):
    (ROOT/name).write_text(json.dumps(data,indent=2)+'\n')


def encode(images,model,reference):
    values=[];available=[];rgb_probs=[]
    with make_detector() as detector:
        for i,image in enumerate(images):
            x,ok=model.features(image,detector);values.append(x);available.append(ok)
            _,_,p=reference.predict_bgr(image[...,::-1].copy());rgb_probs.append(p)
            if i%200==0:print('encoded',i,'/',len(images),flush=True)
    return np.stack(values),np.array(available),np.stack(rgb_probs)


def calls(p,available,threshold=.4):
    y=p.argmax(1);y[(p.max(1)<threshold)|~available]=3;return y


def rescue(rgb,geometry,available,threshold):
    result=np.array(rgb,copy=True)
    use=np.asarray(available,bool)&(rgb.argmax(1)!=0)&(geometry.argmax(1)==0)&(geometry[:,0]>=threshold)
    result[use]=[1.,0.,0.]
    return result,use


def guard(truth,baseline,prediction):
    return not any(y in (1,2) and b==y and p!=y for y,b,p in zip(truth,baseline,prediction))


def calibrate():
    import torch
    if (ROOT/'selection.json').exists():raise FileExistsError('Selection already frozen')
    torch.set_num_threads(2);cv2.setNumThreads(2)
    model=Predictor(ROOT/'pose.pt');reference=ChordPredictor(BASELINE)
    rows,images,audit=load_inputs(DATA,'train');ids=[i for i,r in enumerate(rows)if r['view']==0]
    train_rows=[rows[i]for i in ids];x,ok,_=encode(images[ids],model,reference)
    # All58 old validation photos, including the34 other chords; none are fitted.
    from finger_fret_named import load
    images,_,_,allrows,provenance=load('scratch/finger_fret_20261108/prepared_named','scratch/finger_fret_20261108/prepared')
    vi=[i for i,r in enumerate(allrows)if r['split']=='valid'];valid_rows=[allrows[i]for i in vi]
    from PIL import Image
    import hashlib
    native=[]
    for row in valid_rows:
        path=Path('scratch/finger_fret_20261108/albert_data')/row['image']
        if sha256(path)!=row['image_sha256']:raise ValueError('Native validation photo changed')
        photo=np.asarray(Image.open(path).convert('RGB'));x0,y0,x1,y1=row['crop']
        native.append(prepare_rgb(photo[y0:y1,x0:x1,::-1].copy()))
    native=np.stack(native)
    vx,vok,rgb=encode(native,model,reference)
    np.savez_compressed(Path('scratch/joint_contact_20261109')/(ROOT.name+'_head_features.npz'),train=x,train_available=ok,validation=vx,validation_available=vok,validation_rgb=rgb)
    validation_pixels_sha256=hashlib.sha256(native.tobytes()).hexdigest()
    truth=np.array([LABELS.index(r['chord'])if r['chord']in LABELS else 3 for r in valid_rows]);baseline=rgb.argmax(1)
    usable=np.flatnonzero(ok)
    if len(set(r['chord']for i,r in enumerate(train_rows)if ok[i]))!=3:raise ValueError('Missing usable training chord class')
    states={(cw,epoch):state for cw in (1,2) for epoch,state in train_head(x[usable],[train_rows[i]for i in usable],(10,20,30),cw).items()}
    records=[];payloads=[]
    for (c_weight,epoch),state in states.items():
        p=probabilities(vx,state)
        for threshold in (.4,.5,.6,.7,.8,.9,.95,.99,1.01):
            combined,use=rescue(rgb,p,vok,threshold);pred=combined.argmax(1)
            record={'epoch':epoch,'c_weight':c_weight,'threshold':threshold,'preserves_every_correct_G_D':guard(truth,baseline,pred),
                    'validation':metrics(truth,pred),'overrides':int(np.sum(use&(baseline!=0))),
                    'C_gain':int(np.sum((truth==0)&(pred==0))-np.sum((truth==0)&(baseline==0)))}
            records.append(record);payloads.append((state,p,pred,use))
    eligible=[i for i,r in enumerate(records)if r['preserves_every_correct_G_D']]
    selected=max(eligible,key=lambda i:(records[i]['C_gain'],-records[i]['overrides'],records[i]['threshold'],-records[i]['epoch'],-records[i]['c_weight']))
    state,p,pred,use=payloads[selected];record=records[selected]
    meta={'labels':list(LABELS),'features':'21-joint relationships, fitted line orientation,5 contact scores and quality flag; no RGB embeddings',
          'field_policy':getattr(model,'FIELD_POLICY','MediaPipe-assisted hand crop; missing geometry retains RGB reference'),
          'pose_sha256':sha256(ROOT/'pose.pt'),'baseline_sha256':sha256(BASELINE),'training_audit':audit,'training_rows':len(train_rows),'usable_training_rows':len(usable),'validation_data':provenance,'validation_input':'Native source crop prepared with the existing224px RGB preprocessing; no intermediate128px pose resizing','validation_pixels_sha256':validation_pixels_sha256,'selected':record,'test_or_reused_143_scores_inspected_during_selection':False}
    np.savez_compressed(ROOT/'chord_head.npz',**state,metadata=np.array(json.dumps(meta)))
    save('selection.json',{**meta,'head_sha256':sha256(ROOT/'chord_head.npz'),'candidates':records,'baseline_validation':metrics(truth,baseline),'pure_geometry_validation':metrics(truth,calls(p,vok)),'deployment_approved':False})
    save('validation_predictions.json',[{'image':r['image'],'truth':int(y),'baseline':int(b),'pure':int(g),'prediction':int(c),'available':bool(a),'rescue':bool(u),'probabilities':q.tolist(),'rgb_probabilities':z.tolist()}for r,y,b,g,c,a,u,q,z in zip(valid_rows,truth,baseline,calls(p,vok),pred,vok,use,p,rgb)])
    print(json.dumps(record),flush=True)


def score():
    import torch
    if (ROOT/'reused_results.json').exists():raise FileExistsError('Retain first frozen scoring')
    selected=json.loads((ROOT/'selection.json').read_text())
    frozen=json.loads((ROOT/'evaluation_freeze.json').read_text())
    if any(sha256(path)!=digest for path,digest in {**frozen['files'],**frozen['local_assets']}.items()):raise ValueError('Frozen runtime code or model changed')
    assert sha256(ROOT/'pose.pt')==selected['pose_sha256']and sha256(ROOT/'chord_head.npz')==selected['head_sha256']and sha256(BASELINE)==selected['baseline_sha256']
    with np.load(ROOT/'chord_head.npz',allow_pickle=False)as z:state={k:z[k]for k in ('mean','std','weight','bias')}
    torch.set_num_threads(4);cv2.setNumThreads(2);model=Predictor(ROOT/'pose.pt');reference=ChordPredictor(BASELINE)
    rows,images,audit=load_inputs(DATA,'evaluation');assert len(rows)==143
    x,ok,rgb=encode(images,model,reference);p=probabilities(x,state);combined,use=rescue(rgb,p,ok,selected['selected']['threshold'])
    raw=calls(p,ok);pure=np.c_[p,np.zeros(len(p))];pure[~ok]=[0,0,0,1]
    ledger=[{**{k:r[k]for k in ('frame_id','hold_id','instructor_id','chord','split')},'truth':LABELS.index(r['chord']),'available':bool(a),'rescue':bool(u),'baseline':int(b),'pure':int(g),'prediction':int(c),'probabilities':q.tolist(),'rgb_probabilities':z.tolist(),'combined_probabilities':v.tolist()}for r,a,u,b,g,c,q,z,v in zip(rows,ok,use,rgb.argmax(1),raw,combined.argmax(1),p,rgb,combined)]
    partitions={}
    for split in sorted({r['split']for r in ledger}):
        sub=[r for r in ledger if r['split']==split];truth=[r['truth']for r in sub]
        metrics_by_kind={k:metrics(truth,[r[k]for r in sub])for k in ('baseline','pure','prediction')}
        out={'frames':len(sub),'available':sum(r['available']for r in sub),'frame':metrics_by_kind}
        if split=='external':
            groups=defaultdict(list)
            for i,r in enumerate(rows):
                if r['split']==split:groups[r['hold_id']].append(i)
            htruth=[];bs=[];gs=[];cs=[];holds=[]
            for hold,ids in groups.items():
                assert len(ids)==2 and len({rows[i]['chord']for i in ids})==1
                y=LABELS.index(rows[ids[0]]['chord']);b=int(rgb[ids].mean(0).argmax());a=pure[ids].mean(0);g=int(a.argmax())if a.max()>=.4 else 3;c=int(combined[ids].mean(0).argmax())
                htruth.append(y);bs.append(b);gs.append(g);cs.append(c);holds.append({'hold_id':hold,'truth':y,'baseline':b,'pure':g,'prediction':c})
            out['hold']={k:metrics(htruth,v)for k,v in zip(('baseline','pure','prediction'),(bs,gs,cs))};save('tutorial_hold_predictions.json',holds)
        partitions[split]=out
    primary=partitions['external']['hold'];own=partitions['secondary']['frame']
    preservation=all(partitions[s][unit]['prediction']['per_class'][c]['correct']>=partitions[s][unit]['baseline']['per_class'][c]['correct']for s,unit in [('external','hold'),('secondary','frame'),('hf_test','frame')]for c in ('G','D'))
    c_gain=primary['prediction']['per_class']['C']['correct']>primary['baseline']['per_class']['C']['correct']
    result={'partitions':partitions,'guard_passed':preservation,'tutorial_C_improved':c_gain,'candidate_passes_reused_regression':bool(preservation and c_gain and selected['selected']['C_gain']>0),'default_changed':False,'audit':audit,'warning':'Reused development comparisons. Generic contact plus guitar press supervision does not verify exact string/fret assignments; no new blind people or live trial.'}
    save('reused_predictions.json',ledger);save('reused_results.json',result)
    timings=[];available_iterations=0;benchmark_ids=np.flatnonzero(ok)[:10]
    if not len(benchmark_ids):benchmark_ids=np.arange(min(10,len(images)))
    with make_detector()as detector:
        for i in range(110):
            image=images[benchmark_ids[i%len(benchmark_ids)]]
            start=time.perf_counter();features,available=model.features(image,detector);_,_,b=reference.predict_bgr(image[...,::-1].copy());q=probabilities(features[None],state);rescue(b[None],q,[available],selected['selected']['threshold'])
            if i>=10:timings.append((time.perf_counter()-start)*1000);available_iterations+=int(available)
    save('latency.json',{'median_ms':float(np.median(timings)),'p95_ms':float(np.percentile(timings,95)),'iterations':100,'warmup':10,'threads':torch.get_num_threads(),'sample_fields':len(benchmark_ids),'usable_geometry_iterations':available_iterations,'selection':'First up to ten fields with usable geometry; fallback fields only if none was usable','includes':'Existing224px hand field, MP-assisted crop,21-joint/contact U-Net when crop exists, geometric features,RGB reference and C-rescue rule','excludes':'Capture, initial hand ROI selection, physical board calibration and temporal smoothing; not live capture-to-decision.'})
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['calibrate','score']);args=parser.parse_args()
    calibrate()if args.command=='calibrate'else score()
