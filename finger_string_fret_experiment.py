"""Bounded joint marker refinement; no website code or upstream model code."""
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from torch import nn
import finger_fret_named as markers
from finger_fret_pose import letterbox
from chord_geometry import affine_view, transform_points
from supervised_model import sha256
from supervised_train import cpu_state, seed_all
from train_basic_chords import save
from nine_joint_specialists import ROOT, WORK
from nine_chord_followup import LABELS
from ta_edge_experiment import fit, predict
from balanced_nine import score, selfcheck

OUT = ROOT / 'finger_string_fret_2026_11_12'
BASE = Path('results/finger_fret_spatial_2026_11_08/pose.pt')
DATA = 'scratch/finger_fret_20261108/prepared_full'
PARENT = 'scratch/finger_fret_20261108/prepared'


def block(a, b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False), nn.GroupNorm(4,b), nn.ReLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False), nn.GroupNorm(4,b), nn.ReLU())


class RefinedDetector(nn.Module):
    """First-pass marker heatmaps feed a small, independently written hourglass."""
    spatial_objective = True

    def __init__(self):
        super().__init__()
        self.first = markers.NamedPredictor(BASE).model
        self.enter = block(27,16); self.down = block(16,32); self.middle = block(32,64)
        self.up = block(96,32); self.finish = block(48,16)
        self.delta = nn.Conv2d(16,11,1); self.present_delta = nn.Linear(16,10)
        nn.init.zeros_(self.delta.weight); nn.init.zeros_(self.delta.bias)
        nn.init.zeros_(self.present_delta.weight); nn.init.zeros_(self.present_delta.bias)

    def stages(self, x):
        f = torch.nn.functional
        features = self.first.backbone(x)
        initial = self.first.markers(features); usable = self.first.availability(features.mean((2,3)))
        feedback = initial.flatten(2).softmax(2).reshape_as(initial)*(2*np.pi*1.5**2)
        feedback = torch.cat([feedback[:,:4],initial[:,4:5].sigmoid(),feedback[:,5:]],1).clamp_max(1)
        a = self.enter(torch.cat([features, feedback],1))
        b = self.down(f.avg_pool2d(a,2)); c = self.middle(f.avg_pool2d(b,2))
        d = self.up(torch.cat([f.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
        refined = self.finish(torch.cat([f.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1))
        return (initial,usable), (initial+self.delta(refined), usable+self.present_delta(refined.mean((2,3))))

    def forward(self, x): return self.stages(x)[1]


def infer(model, images, device):
    model.eval(); maps=[]; availability=[]
    with torch.inference_mode():
        for start in range(0,len(images),8):
            x=torch.from_numpy(images[start:start+8].transpose(0,3,1,2).copy()).float().to(device)/255
            logits,present=model(x)
            maps.append(markers.marker_maps(model,logits).cpu().numpy()); availability.append(present.sigmoid().cpu().numpy())
    maps=np.concatenate(maps); availability=np.concatenate(availability)
    assert np.isfinite(maps).all() and np.isfinite(availability).all()
    return maps,availability


def train():
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists(): raise FileExistsError('Preserve original run')
    seed_all(581); torch.set_num_threads(2); cv2.setNumThreads(2)
    # MPS scatter backward lacks a deterministic kernel; keep the fixed seed.
    torch.use_deterministic_algorithms(True, warn_only=True)
    images,points,valid,rows,provenance=markers.load(DATA,PARENT)
    ti=np.array([i for i,r in enumerate(rows) if r['split']=='train'])
    vi=np.array([i for i,r in enumerate(rows) if r['split']=='valid'])
    assert len(ti)==510 and len(vi)==58 and not set(ti)&set(vi)
    assert sha256(BASE)==json.loads(Path('results/finger_fret_spatial_2026_11_08/selection.json').read_text())['pose_sha256']
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model=RefinedDetector().to(device)
    save(OUT/'protocol.json',{'method':'Original compact two-stage joint finger/string/fret heatmap refinement; warm-start previous spatial detector, not upstream weights or exact paper reproduction',
        'base_sha256':sha256(BASE),'code_sha256':sha256(__file__),'data':provenance,'train_fields':510,'validation_fields':58,'test_fields_used':0,
        'budget':{'max_epochs':12,'max_training_seconds':540,'paid_compute':False},'device':str(device),'seed':581,
        'repeatability':'Fixed seed; deterministic algorithms warn-only because MPS scatter backward has no deterministic implementation. Prior interrupted attempt failed before any optimizer step.',
        'selection':'Highest mean finger/string/fret F1 on existing exposed 58-photo validation, calibrate thresholds there; never nine-chord development selection',
        'nine_chord_plan':'Same training-only held-creator RBF selection for old/new detectors: descriptor62 or descriptor62+frozen441D joints; gamma .25/1, ridge1; unknown cutoff .4. All 27 development holds retained.',
        'limits':'Albert reuse terms unresolved; local research only, no raw media or weights redistributed. Provisional marker row identities, not physical contacts; anonymous photo person identities unresolved.'})
    groups=[{'params':model.first.parameters(),'lr':.0001}, {'params':[p for n,p in model.named_parameters() if not n.startswith('first.')],'lr':.001}]
    optimizer=torch.optim.AdamW(groups,weight_decay=.0001)
    source=np.array([int(not rows[i]['image'].startswith('0/')) for i in ti]); counts=np.bincount(source)
    weights=len(ti)/(2*counts[source]); rng=np.random.default_rng(581)
    baseline=markers.NamedPredictor(BASE); baseline_maps,baseline_available=infer(baseline.model.to(device),images[vi],device)
    thresholds,distance,metric=markers.calibrate(baseline_maps,baseline_available,points[vi],valid[vi])
    save(OUT/'baseline_localization.json',{'thresholds':thresholds,'fret_distance':distance,'metrics':metric})
    del baseline,baseline_maps,baseline_available
    started=time.monotonic(); best=-1.; history=[]; trained=False
    for epoch in range(1,13):
        model.train(); order=rng.permutation(len(ti)); losses=[]
        for start in range(0,len(order),8):
            if time.monotonic()-started>540: break
            slots=order[start:start+8]; ids=ti[slots]; xs=[]; ps=[]
            for i in ids:
                rgb,matrix=affine_view(images[i],rng.uniform(-15,15),rng.uniform(.9,1),rng.uniform(-1,1,2))
                xs.append(np.clip(rgb.astype(float)*rng.uniform(.8,1.2),0,255).astype(np.uint8))
                ps.append(transform_points(points[i].reshape(-1,2),matrix).reshape(points[i].shape))
            x=torch.from_numpy(np.stack(xs).transpose(0,3,1,2).copy()).float().to(device)/255
            target,mask=markers.target_maps(torch.from_numpy(np.stack(ps)).float(),torch.from_numpy(valid[ids]))
            target,mask=target.to(device),mask.to(device)
            usable=torch.from_numpy(valid[ids][:,[0,1,2,3,5,6,7,8,9,10],0]).float().to(device)
            optimizer.zero_grad(set_to_none=True); initial,refined=model.stages(x); per_image=[]
            for j in range(len(ids)):
                terms=[]
                for logits,present in (initial,refined):
                    terms.append(markers.spatial_loss(logits[j:j+1],target[j:j+1],mask[j:j+1])+.2*nn.functional.binary_cross_entropy_with_logits(present[j],usable[j]))
                per_image.append(.25*terms[0]+terms[1])
            loss=(torch.stack(per_image)*torch.from_numpy(weights[slots]).float().to(device)).mean()
            if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5); optimizer.step(); trained=True
            losses.append(float(loss.detach().cpu()))
        if not losses: break
        maps,available=infer(model,images[vi],device)
        thresholds,distance,metric=markers.calibrate(maps,available,points[vi],valid[vi])
        value=float(np.mean([m['f1'] for m in metric.values()]))
        entry={'epoch':epoch,'batches':len(losses),'mean_loss':float(np.mean(losses)),'validation':metric,'mean_f1':value,'seconds':time.monotonic()-started}
        history.append(entry); save(OUT/'history.json',history)
        if value>best:
            best=value; torch.save({'state_dict':cpu_state(model),'thresholds':thresholds,'fret_distance':distance,'epoch':epoch},OUT/'detector.pt')
        print('epoch',epoch,'mean F1',round(value,3),'seconds',round(entry['seconds']),flush=True)
        if time.monotonic()-started>540: break
    assert trained and best>=0
    save(OUT/'training_result.json',{'selected_checkpoint_sha256':sha256(OUT/'detector.pt'),'completed_epochs':sum(r['batches']==64 for r in history),
        'processed_epochs':len(history),'seconds':time.monotonic()-started,'selected_mean_f1':best,'paid_compute':False,'website_changed':False})


def descriptor(prediction):
    p=prediction
    features,ok=markers.features(p['fingers'][:,:2],p['finger_valid'],p['frets'][:,:2],p['strings'][:,:2],p['string_valid'])
    points=np.concatenate([p['fingers'][:,:2],p['strings'][:,:2]])
    v=(points[-1]-points[4])/5; gap=max(float(np.linalg.norm(v)),1.)
    v=v/gap; u=np.array([v[1],-v[0]])
    xy=(points-points[4:,:].mean(0))@np.stack([u,v],1)/gap
    result=np.r_[features,float(ok),xy.clip(-12,12).ravel(),p['fingers'][:,2],p['strings'][:,2],len(p['frets'])/20]
    assert result.shape==(62,) and np.isfinite(result).all()
    return result


def evaluate():
    if (OUT/'head_selection.json').exists(): raise FileExistsError('Preserve original selection')
    selfcheck(); torch.set_num_threads(2); cv2.setNumThreads(2)
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    rows=json.loads((WORK/'rows.json').read_text()); validation=json.loads(Path('scratch/balanced_nine_20261111/rows.json').read_text())
    with np.load(WORK/'images.npz',allow_pickle=False) as z: images=np.concatenate([z['train'],z['development']])
    images=np.stack([letterbox(image)[0] for image in images])
    with np.load(WORK/'features.npz',allow_pickle=False) as z: joints=np.concatenate([z['train'],z['development']])
    audit=json.loads((ROOT/'specialists_2026_11_12/inputs.json').read_text())
    assert sha256(WORK/'images.npz')==audit['images_sha256'] and sha256(WORK/'features.npz')==audit['feature_sha256']
    person=np.array([r['instructor_id'] for r in rows]); selections={}; candidates={}
    models={}; baseline=markers.NamedPredictor(BASE); base_meta=json.loads((OUT/'baseline_localization.json').read_text())
    models['baseline']=(baseline.model,base_meta['thresholds'],base_meta['fret_distance'])
    payload=torch.load(OUT/'detector.pt',map_location='cpu',weights_only=True)
    model=RefinedDetector(); model.load_state_dict(payload['state_dict'],strict=True)
    models['refined']=(model,payload['thresholds'],payload['fret_distance'])
    # Freeze both classifier selections before scoring any development labels.
    for name,(model,thresholds,distance) in models.items():
        maps,available=infer(model.to(device),images,device)
        predictions=markers.decode(maps,available,thresholds,distance)
        feature=np.stack([descriptor(p) for p in predictions]); np.savez_compressed(OUT/(name+'_features.npz'),feature=feature)
        best=None; trials=[]
        for hybrid in (False,True):
            x=np.c_[joints,feature] if hybrid else feature
            for gamma in (.25,1.):
                cp=np.zeros((477,10))
                for held in sorted(set(person)):
                    ti=np.flatnonzero(person!=held); vi=np.flatnonzero(person==held)
                    state=fit(x[ti],[rows[i] for i in ti],LABELS[:-1],1.,gamma)
                    cp[vi,:9]=predict(x[vi],state)
                metrics,ledger=score(rows,cp); key=(metrics['holds']['balanced_accuracy'],-int(hybrid),-gamma)
                trials.append({'hybrid':hybrid,'gamma':gamma,'metrics':metrics})
                if best is None or key>best[0]: best=(key,hybrid,gamma,ledger)
        _,hybrid,gamma,ledger=best; x=np.c_[joints,feature] if hybrid else feature
        state=fit(x[:477],rows,LABELS[:-1],1.,gamma); np.savez_compressed(OUT/(name+'_head.npz'),**state)
        save(OUT/(name+'_cv_predictions.json'),ledger)
        selections[name]={'hybrid':hybrid,'gamma':gamma,'ridge':1.,'trials':trials,'head_sha256':sha256(OUT/(name+'_head.npz')),
            'features_sha256':sha256(OUT/(name+'_features.npz'))}
        candidates[name]=np.c_[predict(x[477:],state),np.zeros(135)]
        del maps,available
    save(OUT/'head_selection.json',selections)
    results={}
    for name,p in candidates.items():
        metrics,ledger=score(validation,p); results[name]=metrics; save(OUT/(name+'_development_predictions.json'),ledger)
    promote=results['refined']['holds']['correct']>max(17,results['baseline']['holds']['correct'])
    save(OUT/'comparison.json',{'results':results,'improves_exposed_development_control':promote,'website_changed':False,'final_test_opened':False,
        'decision':'Research only: still needs localization improvement, reuse terms, fresh balanced performer test, historical guard and browser parity before any promotion.'})
    print({name:m['holds']['correct'] for name,m in results.items()},'/27',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('command',choices=('train','evaluate'))
    args=parser.parse_args(); {'train':train,'evaluate':evaluate}[args.command]()
