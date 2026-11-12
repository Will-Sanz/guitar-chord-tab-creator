"""Small FreiHAND transfer versus matched additional-guitar-training control."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
import finger_fret_named as markers
from finger_string_fret_experiment import RefinedDetector, infer, descriptor, DATA, PARENT
from freihand_subset import OUT, WORK as FH
from nine_joint_specialists import WORK, ROOT
from chord_geometry import affine_view, transform_points
from finger_fret_pose import letterbox
from supervised_model import sha256
from supervised_train import seed_all, cpu_state
from train_basic_chords import save
from ta_edge_experiment import fit, predict
from nine_chord_followup import LABELS
from balanced_nine import score, selfcheck

INITIAL=ROOT/'finger_string_fret_2026_11_12/detector.pt'


def load_model(path):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    assert all(torch.isfinite(v).all() for v in payload['state_dict'].values())
    model=RefinedDetector(); model.load_state_dict(payload['state_dict'],strict=True)
    return model,payload


def train():
    if (OUT/'protocol.json').exists(): raise FileExistsError('Preserve first training attempt')
    torch.set_num_threads(2)
    photos,points,valid,rows,provenance=markers.load(DATA,PARENT)
    ti=np.array([i for i,r in enumerate(rows) if r['split']=='train']); vi=np.array([i for i,r in enumerate(rows) if r['split']=='valid'])
    assert len(ti)==510 and len(vi)==58
    audit=json.loads((OUT/'inputs.json').read_text()); assert sha256(FH/'inputs.npz')==audit['inputs_sha256']
    with np.load(FH/'inputs.npz',allow_pickle=False) as z: fh=[z[k] for k in ('images','points','valid')]
    assert len(fh[0])==512 and not fh[2][:,4:].any()
    assert sha256(INITIAL)==json.loads((INITIAL.parent/'training_result.json').read_text())['selected_checkpoint_sha256']
    source=np.array([int(not rows[i]['image'].startswith('0/')) for i in ti]); counts=np.bincount(source)
    guitar=(photos[ti],points[ti],valid[ti]); weights=len(ti)/(2*counts[source])
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    save(OUT/'protocol.json',{'initial_checkpoint_sha256':sha256(INITIAL),'code_sha256':sha256(__file__),'subset_inputs_sha256':audit['inputs_sha256'],'guitar_data':provenance,
        'arms':{'control':'3epochs guitar localization +2epochs guitar localization','freihand':'3epochs FreiHAND four-tip pretraining +2epochs identical guitar localization'},
        'selection':'Fixed final epoch5 for each arm, no development selection. Calibrate thresholds on existing exposed58photo validation.',
        'FreiHAND_supervision':'Only projected in-frame index/middle/ring/little tips8/12/16/20. No availability/visibility/contact/string/fret labels invented. Half samples reflected deterministically within seeded augmentation.',
        'optimizer':'AdamW firststage1e-4/newstage3e-4, weight_decay1e-4; batch8; source-balanced guitar loss; intermediate stage weight.25',
        'budget':{'unique_FreiHAND_images':512,'total_epochs_both_arms':10,'total_training_seconds_cap':600,'paid_compute':False},
        'nine_chord_selection':'Same six-known-creator folds for62D marker versus441D+62D hybrid, gamma.25/1 ridge1 cutoff.4, all27 exposed development holds retained; selections frozen before scoring',
        'limits':'Generic-hand pretraining, not guitar/contact GT. Anonymous photo identities unresolved. Seed581, MPS deterministic warn-only. Research-only data/weights remain local.'})
    started=time.monotonic()
    for name in ('control','freihand'):
        seed_all(581); torch.use_deterministic_algorithms(True,warn_only=True)
        model,_=load_model(INITIAL); model.to(device)
        optimizer=torch.optim.AdamW([{'params':model.first.parameters(),'lr':.0001},
            {'params':[p for n,p in model.named_parameters() if not n.startswith('first.')],'lr':.0003}],weight_decay=.0001)
        rng=np.random.default_rng(581); history=[]
        for epoch in range(1,6):
            generic=name=='freihand' and epoch<=3; images,ps,vs=fh if generic else guitar
            order=rng.permutation(len(images)); model.train(); losses=[]
            for start in range(0,len(order),8):
                if time.monotonic()-started>600: raise RuntimeError('Training cap reached; incomplete matched comparison')
                ids=order[start:start+8]; xs=[]; targets=[]
                for i in ids:
                    image=images[i].copy(); q=ps[i].copy()
                    if generic and rng.random()<.5: image=image[:,::-1].copy(); q[...,0]=127-q[...,0]
                    image,matrix=affine_view(image,rng.uniform(-15,15),rng.uniform(.9,1),rng.uniform(-1,1,2))
                    xs.append(np.clip(image.astype(float)*rng.uniform(.8,1.2),0,255).astype(np.uint8))
                    targets.append(transform_points(q.reshape(-1,2),matrix).reshape(q.shape))
                x=torch.from_numpy(np.stack(xs).transpose(0,3,1,2).copy()).float().to(device)/255
                target,mask=markers.target_maps(torch.from_numpy(np.stack(targets)).float(),torch.from_numpy(vs[ids])); target,mask=target.to(device),mask.to(device)
                usable=torch.from_numpy(vs[ids][:,[0,1,2,3,5,6,7,8,9,10],0]).float().to(device)
                optimizer.zero_grad(set_to_none=True); stages=model.stages(x); per=[]
                for j in range(len(ids)):
                    terms=[]
                    for logits,present in stages:
                        loss=markers.spatial_loss(logits[j:j+1],target[j:j+1],mask[j:j+1])
                        if not generic: loss=loss+.2*torch.nn.functional.binary_cross_entropy_with_logits(present[j],usable[j])
                        terms.append(loss)
                    per.append(.25*terms[0]+terms[1])
                w=np.ones(len(ids),np.float32) if generic else weights[ids].astype(np.float32)
                loss=(torch.stack(per)*torch.from_numpy(w).to(device)).mean()
                if not torch.isfinite(loss): raise ValueError('Nonfinite transfer loss')
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); optimizer.step(); losses.append(float(loss.detach().cpu()))
            history.append({'epoch':epoch,'source':'FreiHAND' if generic else 'guitar','batches':len(losses),'loss':float(np.mean(losses)),'seconds_total':time.monotonic()-started})
            save(OUT/(name+'_history.json'),history); print(name,'epoch',epoch,'seconds_total',round(time.monotonic()-started),flush=True)
        maps,availability=infer(model,photos[vi],device)
        thresholds,distance,metric=markers.calibrate(maps,availability,points[vi],valid[vi])
        torch.save({'state_dict':cpu_state(model),'thresholds':thresholds,'fret_distance':distance,'epoch':5},OUT/(name+'_detector.pt'))
        save(OUT/(name+'_localization.json'),metric)
    save(OUT/'training_result.json',{'seconds':time.monotonic()-started,'completed_epochs_per_arm':5,'paid_compute':False,
        'checkpoint_hashes':{name:sha256(OUT/(name+'_detector.pt')) for name in ('control','freihand')}})


def evaluate():
    if (OUT/'head_selection.json').exists(): raise FileExistsError('Preserve original head selections')
    selfcheck(); torch.set_num_threads(2); device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    rows=json.loads((WORK/'rows.json').read_text()); validation=json.loads(Path('scratch/balanced_nine_20261111/rows.json').read_text())
    audit=json.loads((ROOT/'specialists_2026_11_12/inputs.json').read_text())
    assert sha256(WORK/'images.npz')==audit['images_sha256'] and sha256(WORK/'features.npz')==audit['feature_sha256']
    with np.load(WORK/'images.npz',allow_pickle=False) as z: images=np.stack([letterbox(im)[0] for im in np.concatenate([z['train'],z['development']])])
    with np.load(WORK/'features.npz',allow_pickle=False) as z: joints=np.concatenate([z['train'],z['development']])
    people=np.array([r['instructor_id'] for r in rows]); selections={}; candidates={}
    trained=json.loads((OUT/'training_result.json').read_text())
    for name in ('control','freihand'):
        assert sha256(OUT/(name+'_detector.pt'))==trained['checkpoint_hashes'][name]
        model,payload=load_model(OUT/(name+'_detector.pt')); maps,availability=infer(model.to(device),images,device)
        feature=np.stack([descriptor(p) for p in markers.decode(maps,availability,payload['thresholds'],payload['fret_distance'])]); del maps,availability
        np.savez_compressed(OUT/(name+'_features.npz'),feature=feature)
        best=None; trials=[]
        for hybrid in (False,True):
            x=np.c_[joints,feature] if hybrid else feature
            for gamma in (.25,1.):
                cp=np.zeros((477,10))
                for held in sorted(set(people)):
                    ti=np.flatnonzero(people!=held); vi=np.flatnonzero(people==held)
                    state=fit(x[ti],[rows[i] for i in ti],LABELS[:-1],1.,gamma); cp[vi,:9]=predict(x[vi],state)
                metrics,ledger=score(rows,cp); key=(metrics['holds']['balanced_accuracy'],-int(hybrid),-gamma)
                trials.append({'hybrid':hybrid,'gamma':gamma,'metrics':metrics})
                if best is None or key>best[0]:best=(key,hybrid,gamma,ledger)
        _,hybrid,gamma,ledger=best; x=np.c_[joints,feature] if hybrid else feature
        state=fit(x[:477],rows,LABELS[:-1],1.,gamma); np.savez_compressed(OUT/(name+'_head.npz'),**state)
        save(OUT/(name+'_cv_predictions.json'),ledger)
        selections[name]={'hybrid':hybrid,'gamma':gamma,'trials':trials,'features_sha256':sha256(OUT/(name+'_features.npz')),'head_sha256':sha256(OUT/(name+'_head.npz'))}
        candidates[name]=np.c_[predict(x[477:],state),np.zeros(135)]
    save(OUT/'head_selection.json',selections)
    results={}
    for name,p in candidates.items():
        metrics,ledger=score(validation,p); results[name]=metrics; save(OUT/(name+'_development_predictions.json'),ledger)
    save(OUT/'comparison.json',{'results':results,'improves_matched_control':results['freihand']['holds']['correct']>results['control']['holds']['correct'],
        'improves_website_control':results['freihand']['holds']['correct']>15,'website_changed':False,'final_test_opened':False})
    print({name:m['holds']['correct'] for name,m in results.items()},'/27',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('command',choices=('train','evaluate')); args=parser.parse_args()
    {'train':train,'evaluate':evaluate}[args.command]()
