"""Restore RGB evidence and test additive view kernels with broader training."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
import torch
from balanced_nine import score, selfcheck
from nine_goal_train import data
from nine_joint_specialists import ROOT, WORK, PARENT
from freihand_pretrain import load_model
from finger_string_fret_experiment import infer, descriptor
import finger_fret_named as markers
from finger_fret_pose import letterbox
from joint_graph_experiment import distance, weights
from nine_chord_followup import LABELS
from supervised_model import normalized, sha256
from eight_chord_neural import load_checkpoint
from train_basic_chords import save

OUT=ROOT/'chord_context_repair_2026_11_12'
CACHE=Path('scratch/chord_context_repair_20261112')
RGB=Path('results/eight_chord_teachers_2026_11_09/finetuned.pt')
POSE=ROOT/'freihand_pretrain_2026_11_12'


def view_kernel(rgb_distance,geometry_distance,alpha):
    if not 0<=alpha<=1: raise ValueError('Geometry weight must be in [0,1]')
    return (1-alpha)*np.exp(-rgb_distance)+alpha*np.exp(-geometry_distance)


def probabilities(k,state):
    p=np.maximum(k@state['coef'],0); p[p.sum(1)==0]=1
    return np.c_[p/p.sum(1,keepdims=True),np.zeros(len(p))]


def standardized(train,query,weight):
    mean=np.average(train,axis=0,weights=weight)
    std=np.sqrt(np.average((train-mean)**2,axis=0,weights=weight)).clip(.05)
    return ((train-mean)/std).clip(-12,12),((query-mean)/std).clip(-12,12),mean,std


def prepare():
    OUT.mkdir(exist_ok=True); CACHE.mkdir(exist_ok=True)
    if (OUT/'inputs.json').exists(): raise FileExistsError('Preserve first extraction')
    torch.set_num_threads(2); started=time.monotonic()
    old,images,validation,vimages=data(); keep=[i for i,r in enumerate(old) if r['chord']!='unknown']
    extra=json.loads((WORK/'rows.json').read_text()); audit=json.loads((ROOT/'specialists_2026_11_12/inputs.json').read_text())
    assert sha256(WORK/'images.npz')==audit['images_sha256'] and sha256(WORK/'features.npz')==audit['feature_sha256']
    assert sha256(PARENT/'pose_features.npz')==json.loads((ROOT/'pose/selection.json').read_text())['feature_sha256']
    with np.load(WORK/'images.npz',allow_pickle=False) as z: images=np.concatenate([images[keep],z['train'],z['development']])
    with np.load(PARENT/'pose_features.npz',allow_pickle=False) as z: old_joints=z['features'][:2654][keep]
    with np.load(WORK/'features.npz',allow_pickle=False) as z:joints=np.concatenate([old_joints,z['train'],z['development']])
    rows=[old[i] for i in keep]+extra; n=len(rows); assert n==2991 and len(images)==n+135 and len(keep)==2514
    assert not {hashlib.sha256(im.tobytes()).hexdigest() for im in images[:n]}&{hashlib.sha256(im.tobytes()).hexdigest() for im in images[n:]}
    model_hash=json.loads((POSE/'training_result.json').read_text())['checkpoint_hashes']['freihand']
    assert sha256(POSE/'freihand_detector.pt')==model_hash
    detector,meta=load_model(POSE/'freihand_detector.pt'); device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    detector.to(device); old_markers=[]
    for start in range(0,2514,64):
        maps,available=infer(detector,np.stack([letterbox(im)[0] for im in images[start:min(start+64,2514)]]),device)
        old_markers.extend(descriptor(p) for p in markers.decode(maps,available,meta['thresholds'],meta['fret_distance']))
    old_markers=np.stack(old_markers); del maps,available,detector
    selected=json.loads((POSE/'head_selection.json').read_text())['freihand']
    assert sha256(POSE/'freihand_features.npz')==selected['features_sha256']
    with np.load(POSE/'freihand_features.npz',allow_pickle=False) as z: marker=np.concatenate([old_markers,z['feature']])
    assert sha256(RGB)=='49d8476632c5544f9d6bd430b83706ce8a8effedc474a1475536106ee835d8fc'
    encoder,_=load_checkpoint(RGB); encoder.to(device); encoded=[]
    with torch.inference_mode():
        for start in range(0,len(images),16):
            x=torch.from_numpy(normalized(images[start:start+16])).to(device)
            encoded.append(encoder.features(x).mean((2,3)).cpu().numpy())
    rgb=np.concatenate(encoded); geometry=np.c_[joints,marker]
    assert rgb.shape==(3126,1280) and geometry.shape==(3126,503)
    np.savez_compressed(CACHE/'features.npz',rgb=rgb,geometry=geometry)
    save(CACHE/'rows.json',{'train':rows,'development':validation})
    save(OUT/'inputs.json',{'feature_sha256':sha256(CACHE/'features.npz'),'rows_sha256':sha256(CACHE/'rows.json'),'code_sha256':sha256(__file__),
        'RGB_checkpoint_sha256':sha256(RGB),'detector_checkpoint_sha256':model_hash,'training_fields':2991,'legacy_known_fields':2514,'licensed_video_fields':477,
        'cv_video_holds':48,'cv_known_creators':6,'development_fields':135,'development_holds':27,'seconds':time.monotonic()-started,
        'class_counts':dict(Counter(r['chord'] for r in rows)),'no_exact_training_development_pixel_overlap':True,
        'limits':'Legacy photo people unresolved; six named-creator folds do not prove global person independence. Existing RGB weights may share anonymous photo identities. No new data, audio, raw-media redistribution or neural-network training.'})
    print('Prepared2991train/135development; seconds',round(time.monotonic()-started),flush=True)


def fit():
    if (OUT/'declaration.json').exists(): raise FileExistsError('Preserve first fixed comparison')
    selfcheck(); audit=json.loads((OUT/'inputs.json').read_text())
    assert sha256(CACHE/'features.npz')==audit['feature_sha256'] and sha256(CACHE/'rows.json')==audit['rows_sha256']
    with np.load(CACHE/'features.npz',allow_pickle=False) as z: rgb=z['rgb']; geo=z['geometry']
    records=json.loads((CACHE/'rows.json').read_text()); rows=records['train']; validation=records['development']; n=len(rows)
    people=np.array([r['instructor_id'] for r in rows]); cv_ids=np.arange(2514,n); cv_rows=[rows[i] for i in cv_ids]
    held_people=sorted({r['instructor_id'] for r in cv_rows}); assert len(held_people)==6
    assert not set(people[:2514])&set(held_people)
    configs={'geometry':1.,'RGB':0.,'additive_RGB_geometry':.5}
    save(OUT/'declaration.json',{'comparisons':configs,'ridge':1.,'gamma_each_view':1.,'cutoff':.4,
        'selection':'Select RGB or additive candidate by balanced training OOF hold accuracy, prefer RGB on tie. Geometry is a diagnostic control. All choices frozen before27hold scoring.',
        'folds':'Each of six known licensed-video creators withheld from fitted chord heads. Legacy anonymous photos remain background training; their person identities are unresolved.',
        'feature_sha256':audit['feature_sha256'],'code_sha256':sha256(__file__),'neural_training':False,'paid_compute':False})
    started=time.monotonic(); cp={name:np.zeros((477,10)) for name in configs}
    for held in held_people:
        ti=np.flatnonzero(people!=held); vi=np.flatnonzero(people==held); w=weights([rows[i] for i in ti])
        r,v,_,_=standardized(rgb[ti],rgb[vi],w); g,u,_,_=standardized(geo[ti],geo[vi],w)
        rd,gd=distance(r,r),distance(g,g); rq,gq=distance(v,r),distance(u,g)
        y=np.eye(9)[[LABELS.index(rows[i]['chord']) for i in ti]]
        for name,alpha in configs.items():
            k=view_kernel(rd,gd,alpha); k.flat[::len(k)+1]+=1/w
            coef=cho_solve(cho_factor(k,lower=True),y); cp[name][vi-2514]=probabilities(view_kernel(rq,gq,alpha),{'coef':coef})
        print('completed creator fold; seconds',round(time.monotonic()-started),flush=True)
    metrics={}
    for name,p in cp.items():
        m,ledger=score(cv_rows,p); metrics[name]=m; save(OUT/(name+'_cv_predictions.json'),ledger)
    selected=max(('RGB','additive_RGB_geometry'),key=lambda name:(metrics[name]['holds']['balanced_accuracy'],name=='RGB'))
    save(OUT/'selection.json',{'selected':selected,'cv':metrics,'development_used_for_selection':False})
    candidates={}; w=weights(rows); r,v,rm,rs=standardized(rgb[:n],rgb[n:],w); g,u,gm,gs=standardized(geo[:n],geo[n:],w)
    rd,gd=distance(r,r),distance(g,g); rq,gq=distance(v,r),distance(u,g); y=np.eye(9)[[LABELS.index(row['chord']) for row in rows]]
    hashes={}
    for name,alpha in configs.items():
        k=view_kernel(rd,gd,alpha); k.flat[::len(k)+1]+=1/w; coef=cho_solve(cho_factor(k,lower=True),y)
        np.savez_compressed(OUT/(name+'.npz'),rgb_mean=rm,rgb_std=rs,geo_mean=gm,geo_std=gs,rgb_centers=r,geo_centers=g,coef=coef,alpha=alpha)
        hashes[name]=sha256(OUT/(name+'.npz')); candidates[name]=probabilities(view_kernel(rq,gq,alpha),{'coef':coef})
    save(OUT/'model_hashes.json',hashes)
    results={}
    for name,p in candidates.items():
        m,ledger=score(validation,p); results[name]=m; save(OUT/(name+'_development_predictions.json'),ledger)
    save(OUT/'comparison.json',{'selected':selected,'results':results,'seconds':time.monotonic()-started,'website_changed':False,'final_test_opened':False})
    print({name:m['holds']['correct'] for name,m in results.items()},'/27;selected',selected,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('command',choices=('prepare','fit'));args=parser.parse_args()
    {'prepare':prepare,'fit':fit}[args.command]()
