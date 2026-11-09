"""Validation-only selection and frozen C/G/D comparison for GuiFiR relationships."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from guifir_relationships import RelationshipPredictor
from guifir_pose import FEATURE_SIZE
from supervised_model import ChordPredictor,sha256,LABELS,prepare_rgb
from ta_chords_experiment import load_inputs,probabilities
from transformer_experiment import train_head
from finger_fret_chords import metrics

ROOT=Path(__file__).resolve().parent
BASELINE='results/ta_feedback_2026_11_08/selected_rgb.pt'
DATA='scratch/ta_feedback_20261108/chord_data'
MODES=('relationships','pose_only')


def save(name,data):(ROOT/name).write_text(json.dumps(data,indent=2)+'\n')


def calls(p,available):
    y=p.argmax(1);y[(p.max(1)<.4)|~available]=3;return y


def rescue(rgb,p,available,threshold):
    output=rgb.copy();use=available&(rgb.argmax(1)!=0)&(p.argmax(1)==0)&(p[:,0]>=threshold);output[use]=[1.,0.,0.];return output,use


def guard(truth,baseline,pred):return not any(y in (1,2)and b==y and p!=y for y,b,p in zip(truth,baseline,pred))


def encode(images,model,reference):
    xs=[];oks=[];rgb=[]
    for i,image in enumerate(images):
        x,ok=model.features(image);xs.append(x);oks.append(ok);rgb.append(reference.predict_bgr(image[...,::-1].copy())[2])
        if i%200==0:print('encoded',i,'/',len(images),flush=True)
    return np.stack(xs),np.array(oks,bool),np.stack(rgb)


def calibrate():
    import torch
    from PIL import Image
    from finger_fret_named import load
    if (ROOT/'selection.json').exists():raise FileExistsError('Retain first validation selection')
    torch.set_num_threads(2);cv2.setNumThreads(2);model=RelationshipPredictor(ROOT/'relationships.pt');reference=ChordPredictor(BASELINE)
    rows,images,audit=load_inputs(DATA,'train');ids=[i for i,r in enumerate(rows)if r['view']==0];train_rows=[rows[i]for i in ids];x,ok,_=encode(images[ids],model,reference)
    _,_,_,allrows,provenance=load('scratch/finger_fret_20261108/prepared_named','scratch/finger_fret_20261108/prepared');valid_rows=[r for r in allrows if r['split']=='valid'];native=[]
    for row in valid_rows:
        path=Path('scratch/finger_fret_20261108/albert_data')/row['image']
        if sha256(path)!=row['image_sha256']:raise ValueError('Native validation photo changed')
        photo=np.asarray(Image.open(path).convert('RGB'));x0,y0,x1,y1=row['crop'];native.append(prepare_rgb(photo[y0:y1,x0:x1,::-1].copy()))
    native=np.stack(native);vx,vok,rgb=encode(native,model,reference);truth=np.array([LABELS.index(r['chord'])if r['chord']in LABELS else 3 for r in valid_rows]);baseline=rgb.argmax(1)
    assert len(truth)==58 and [int(np.sum((truth==i)&(baseline==i)))for i in range(3)]==[5,2,8]
    np.savez_compressed(Path('scratch/guifir_model_20261109')/(ROOT.name+'_chord_features.npz'),train=x,train_available=ok,validation=vx,validation_available=vok,validation_rgb=rgb)
    usable=np.flatnonzero(ok)
    if len({r['chord']for i,r in enumerate(train_rows)if ok[i]})!=3:raise ValueError('Missing usable chord-training class')
    variants={};ledgers={}
    for mode in MODES:
        width=x.shape[1]if mode=='relationships'else FEATURE_SIZE;states={(cw,e):s for cw in (1,2)for e,s in train_head(x[usable,:width],[train_rows[i]for i in usable],(10,20,30),cw).items()};records=[];payloads=[]
        for (cw,epoch),state in states.items():
            p=probabilities(vx[:,:width],state)
            for threshold in (.4,.5,.6,.7,.8,.9,.95,.99,1.01):
                combined,use=rescue(rgb,p,vok,threshold);pred=combined.argmax(1);record={'epoch':epoch,'c_weight':cw,'threshold':threshold,'preserves_every_correct_G_D':guard(truth,baseline,pred),'validation':metrics(truth,pred),'overrides':int(use.sum()),'C_gain':int(np.sum((truth==0)&(pred==0))-np.sum((truth==0)&(baseline==0)))}
                records.append(record);payloads.append((state,p,pred,use))
        eligible=[i for i,r in enumerate(records)if r['preserves_every_correct_G_D']];chosen=max(eligible,key=lambda i:(records[i]['C_gain'],-records[i]['overrides'],records[i]['threshold'],-records[i]['epoch'],-records[i]['c_weight']));state,p,pred,use=payloads[chosen]
        metadata={'mode':mode,'input_features':width,'relationship_checkpoint_sha256':sha256(ROOT/'relationships.pt'),'baseline_sha256':sha256(BASELINE),'training_rows':len(train_rows),'usable_training_rows':len(usable),'selected':records[chosen],'features':'Frozen public joints, fitted relative board/grid evidence, and GuiFiR-trained string/fret probabilities for the primary; no RGB embeddings','limits':'Finite geometric estimates are not verified hand presence/contact points or calibrated physical string/fret identities.'}
        head=ROOT/(mode+'_head.npz');np.savez_compressed(head,**state,metadata=np.array(json.dumps(metadata)))
        variants[mode]={**metadata,'head_sha256':sha256(head),'candidates':records,'raw_validation':metrics(truth,calls(p,vok))}
        ledgers[mode]=[{'image':r['image'],'truth':int(y),'available':bool(a),'baseline':int(b),'pure':int(g),'prediction':int(c),'rescue':bool(u),'probabilities':q.tolist(),'rgb_probabilities':z.tolist()}for r,y,a,b,g,c,u,q,z in zip(valid_rows,truth,vok,baseline,calls(p,vok),pred,use,p,rgb)]
    save('selection.json',{'variants':variants,'baseline_validation':metrics(truth,baseline),'training_audit':audit,'validation_data':provenance,'validation_pixels_sha256':__import__('hashlib').sha256(native.tobytes()).hexdigest(),'new_143_scores_inspected':False,'primary_mode':'relationships','app_defaults_changed':False});save('validation_predictions.json',ledgers)
    print(json.dumps({k:v['selected']for k,v in variants.items()}),flush=True)


def summarize(rows,p,ok,rgb,threshold):
    combined,use=rescue(rgb,p,ok,threshold);raw=calls(p,ok);pure=np.c_[p,np.zeros(len(p))];pure[~ok]=[0,0,0,1];parts={};holds=[]
    ledger=[{'frame_id':r['frame_id'],'hold_id':r['hold_id'],'split':r['split'],'truth':LABELS.index(r['chord']),'available':bool(a),'rescue':bool(u),'baseline':int(b),'pure':int(g),'prediction':int(c),'probabilities':q.tolist(),'rgb_probabilities':z.tolist(),'combined_probabilities':v.tolist()}for r,a,u,b,g,c,q,z,v in zip(rows,ok,use,rgb.argmax(1),raw,combined.argmax(1),p,rgb,combined)]
    for split in sorted({r['split']for r in rows}):
        sub=[r for r in ledger if r['split']==split];truth=[r['truth']for r in sub];part={'frames':len(sub),'available':sum(r['available']for r in sub),'frame':{key:metrics(truth,[r[key]for r in sub])for key in ('baseline','pure','prediction')}}
        if split=='external':
            groups=defaultdict(list)
            for i,r in enumerate(rows):
                if r['split']==split:groups[r['hold_id']].append(i)
            for hold,ids in groups.items():
                assert len(ids)==2 and len({rows[i]['chord']for i in ids})==1
                bp=rgb[ids].mean(0);gp=pure[ids].mean(0);cp=combined[ids].mean(0);holds.append({'hold_id':hold,'truth':LABELS.index(rows[ids[0]]['chord']),'baseline':int(bp.argmax()),'pure':int(gp.argmax())if gp.max()>=.4 else 3,'prediction':int(cp.argmax())})
            part['hold']={key:metrics([r['truth']for r in holds],[r[key]for r in holds])for key in ('baseline','pure','prediction')}
        parts[split]=part
    preserved=all(parts[s][unit]['prediction']['per_class'][c]['correct']>=parts[s][unit]['baseline']['per_class'][c]['correct']for s,unit in [('external','hold'),('secondary','frame'),('hf_test','frame')]for c in ('G','D'))
    gain=parts['external']['hold']['prediction']['per_class']['C']['correct']>parts['external']['hold']['baseline']['per_class']['C']['correct']
    return {'partitions':parts,'guard_passed':preserved,'tutorial_C_improved':gain},ledger,holds


def score():
    import torch
    if (ROOT/'reused_results.json').exists():raise FileExistsError('Retain first frozen comparison')
    frozen=json.loads((ROOT/'evaluation_freeze.json').read_text())
    if any(sha256(p)!=h for p,h in {**frozen['files'],**frozen['local_assets']}.items()):raise ValueError('Frozen model/runtime changed')
    torch.set_num_threads(4);cv2.setNumThreads(2);selection=json.loads((ROOT/'selection.json').read_text());model=RelationshipPredictor(ROOT/'relationships.pt');reference=ChordPredictor(BASELINE)
    rows,images,audit=load_inputs(DATA,'evaluation');assert len(rows)==143;x,ok,rgb=encode(images,model,reference);results={};ledgers={};holds={};states={}
    for mode in MODES:
        with np.load(ROOT/(mode+'_head.npz'),allow_pickle=False)as z:state={k:z[k]for k in ('mean','std','weight','bias')}
        width=selection['variants'][mode]['input_features'];p=probabilities(x[:,:width],state);out,ledger,h=summarize(rows,p,ok,rgb,selection['variants'][mode]['selected']['threshold']);out['candidate_passes_reused_regression']=bool(out['guard_passed']and out['tutorial_C_improved']and selection['variants'][mode]['selected']['C_gain']>0);results[mode]=out;ledgers[mode]=ledger;holds[mode]=h;states[mode]=state
    save('reused_results.json',{'variants':results,'primary_mode':'relationships','default_changed':False,'audit':audit,'warning':'Reused development comparisons, unresolved public-source person overlap, estimated grid and weak string labels; no verified contacts or live test.'});save('reused_predictions.json',ledgers);save('tutorial_hold_predictions.json',holds)
    ids=np.flatnonzero(ok)[:10]
    if not len(ids):ids=np.arange(10)
    timings=[];baseline_times=[];available_count=0;state=states['relationships'];threshold=selection['variants']['relationships']['selected']['threshold']
    for i in range(110):
        image=images[ids[i%len(ids)]];start=time.perf_counter();features,available=model.features(image);_,_,b=reference.predict_bgr(image[...,::-1].copy());q=probabilities(features[None],state);rescue(b[None],q,np.array([available]),threshold);elapsed=(time.perf_counter()-start)*1000
        if i>=10:timings.append(elapsed);available_count+=int(available)
    for i in range(110):
        image=images[ids[i%len(ids)]];start=time.perf_counter();reference.predict_bgr(image[...,::-1].copy());elapsed=(time.perf_counter()-start)*1000
        if i>=10:baseline_times.append(elapsed)
    save('latency.json',{'primary_median_ms':float(np.median(timings)),'primary_p95_ms':float(np.percentile(timings,95)),'rgb_median_ms':float(np.median(baseline_times)),'rgb_p95_ms':float(np.percentile(baseline_times,95)),'warmup':10,'iterations':100,'sample_fields':len(ids),'geometry_available_iterations':available_count,'torch_threads':4,'opencv_threads':2,'detector_ort_threads':2,'includes':'Hand detector,pretrained21 joints,line/grid relationships,GuiFiR relationship model,RGB reference,chord head,C correction','excludes':'Capture,initial hand-field setup,physical board calibration,temporal smoothing and actual chord-change response; not live timing.'})
    print(json.dumps({k:{'guard':v['guard_passed'],'C_gain':v['tutorial_C_improved'],'passes':v['candidate_passes_reused_regression']}for k,v in results.items()}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['calibrate','score']);a=p.parse_args();calibrate()if a.command=='calibrate'else score()
