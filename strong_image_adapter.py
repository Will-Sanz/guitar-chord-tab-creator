"""One capped visual fine-tuning run for the strongest model's F/Dm errors."""
import json
from pathlib import Path
import time
import numpy as np
import torch
from strong_image_repair import OUT,CACHE,PARENT,TARGETS,training_data,correct,detector_score
from nine_goal_train import network
from nine_chord_followup import LABELS
from joint_graph_experiment import weights
from chord_geometry import affine_view
from supervised_model import normalized,sha256
from supervised_train import cpu_state,seed_all
from train_basic_chords import save
from balanced_nine import score

RESULT=OUT/'visual_adapter'


def adapter():
    model=network();payload=torch.load(PARENT,map_location='cpu',weights_only=True);model.load_state_dict(payload['state_dict'],strict=True)
    old=model.classifier[-1];head=torch.nn.Linear(768,2)
    with torch.no_grad():
        for i,(target,negative) in enumerate([('F','C'),('Dm','D')]):
            head.weight[i].copy_(old.weight[LABELS.index(target)]-old.weight[LABELS.index(negative)])
            head.bias[i].copy_(old.bias[LABELS.index(target)]-old.bias[LABELS.index(negative)])
    model.classifier[-1]=head
    return model


def infer(model,images,device):
    model.eval();out=[]
    with torch.inference_mode():
        for start in range(0,len(images),16):
            x=torch.from_numpy(normalized(images[start:start+16])).to(device);out.append(model(x).sigmoid().cpu().numpy())
    return np.concatenate(out)


def thresholds(rows,q):
    chosen={};metrics={}
    for c,target in enumerate(TARGETS):
        candidates=[]
        for threshold in (.5,.7,.85,1.01):
            m=detector_score(rows,q[:,c],target,threshold)
            if m['false_positives']==0:candidates.append((m['true_positives'],threshold,m))
        _,t,m=max(candidates,key=lambda x:(x[0],x[1]));chosen[target]=t;metrics[target]=m
    return chosen,metrics


def main():
    RESULT.mkdir(exist_ok=True)
    if (RESULT/'protocol.json').exists():raise FileExistsError('Preserve first fine-tune')
    seed_all(581);torch.use_deterministic_algorithms(True,warn_only=True);torch.set_num_threads(2)
    rows,images,development,dev_images,_=training_data()
    assert rows==json.loads((CACHE/'rows.json').read_text())['train']
    # Two complete named creators for correction calibration; no27hold tuning.
    yb=json.loads(Path('results/nine_goal_2026_11_11/yb_series_sources.json').read_text())[0]['channel_id']
    jared=json.loads(Path('results/nine_goal_2026_11_11/licensed_expanded_sources.json').read_text())['jared14']['channel_id']
    vi=np.array([i for i,r in enumerate(rows) if r['instructor_id'] in (yb,jared)])
    ti=np.array([i for i,r in enumerate(rows) if r['instructor_id'] not in (yb,jared)])
    vr=[{**rows[i],'benchmark':'adapter_validation','hold_id':rows[i].get('hold_id',rows[i]['group'])} for i in vi]
    truth=np.array([r['chord'] for r in rows]);assert all(any(truth[vi]==c) for c in LABELS[:-1])
    assert sha256(PARENT)==json.loads((OUT/'inputs.json').read_text())['checkpoint_sha256']
    model=adapter();device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');model.to(device)
    for parameter in model.parameters():parameter.requires_grad_(False)
    for parameter in model.features[6:].parameters():parameter.requires_grad_(True)
    for parameter in model.classifier.parameters():parameter.requires_grad_(True)
    optimizer=torch.optim.AdamW([{'params':model.features[6:].parameters(),'lr':3e-5},{'params':model.classifier.parameters(),'lr':3e-4}],weight_decay=.01)
    sampling=weights(rows);rng=np.random.default_rng(581)
    groups=[ti[truth[ti]=='F'],ti[truth[ti]=='Dm'],ti[np.isin(truth[ti],('C','D'))],ti[~np.isin(truth[ti],('F','Dm'))]]
    assert all(len(g) for g in groups)
    save(RESULT/'protocol.json',{'method':'Separate conditional image adapter: last ConvNeXt stage and two sigmoid heads fine-tuned; original17/27 model remains immutable fallback',
        'initial_checkpoint_sha256':sha256(PARENT),'code_sha256':sha256(__file__),'seed':581,'targets':TARGETS,
        'split':{'train_fields':len(ti),'calibration_fields':len(vi),'calibration_people':[jared,yb]},
        'budget':{'steps':120,'batch':6,'max_training_seconds':240,'paid_compute':False},
        'sampler':'2F +2Dm +1C/D hard negative +1other non-target per step; source/capture weighting within groups',
        'objective':'Two binary BCE heads, pos_weight2, AdamW laststage3e-5/head3e-4; early six feature modules frozen; flips/rotation/brightness augmentation',
        'selection':'Evaluate40/80/120 steps on held-from-adaptation creators only; zero false-positive hold constraint per head; maximize supported target recall, lower calibration BCE tie. Never27hold development.',
        'limits':'Initial backbone already saw these calibration creators in older training; this is adaptation validation, not globally unseen-person performance. Anonymous photos unresolved. No new media/audio.'})
    started=time.monotonic();history=[];best=None
    for step in range(1,121):
        if time.monotonic()-started>240:break
        model.train();model.features[:6].eval();ids=[]
        for g,count in zip(groups,(2,2,1,1)):ids.extend(rng.choice(g,count,p=sampling[g]/sampling[g].sum()).tolist())
        batch=[]
        for i in ids:
            im,_=affine_view(images[i],rng.uniform(-8,8),rng.uniform(.9,1),rng.uniform(-1,1,2))
            im=np.clip(im.astype(float)*rng.uniform(.85,1.15),0,255).astype(np.uint8)
            if rng.random()<.5:im=im[:,::-1].copy()
            batch.append(im)
        x=torch.from_numpy(normalized(np.stack(batch))).to(device)
        y=torch.tensor([[rows[i]['chord']==target for target in TARGETS] for i in ids],device=device,dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True);loss=torch.nn.functional.binary_cross_entropy_with_logits(model(x),y,pos_weight=x.new_tensor([2,2]))
        if not torch.isfinite(loss):raise ValueError('Nonfinite adapter loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
        if step%40==0:
            q=infer(model,images[vi],device);t,m=thresholds(vr,q)
            ce=float(-np.mean(np.array([[r['chord']==target for target in TARGETS] for r in vr])*np.log(q.clip(1e-8))+(1-np.array([[r['chord']==target for target in TARGETS] for r in vr]))*np.log((1-q).clip(1e-8))))
            key=(sum(v['true_positives'] for v in m.values()),-ce);entry={'step':step,'loss':float(loss.detach().cpu()),'thresholds':t,'calibration':m,'BCE':ce,'seconds':time.monotonic()-started};history.append(entry)
            if best is None or key>best:
                best=key;torch.save({'state_dict':cpu_state(model),'thresholds':t,'step':step},RESULT/'model.pt')
            save(RESULT/'history.json',history);print('step',step,'validation',m,'seconds',round(time.monotonic()-started),flush=True)
    if best is None:raise RuntimeError('Budget ended before a calibration checkpoint')
    payload=torch.load(RESULT/'model.pt',map_location='cpu',weights_only=True);model.load_state_dict(payload['state_dict'],strict=True)
    q=infer(model,dev_images,device)
    with np.load(CACHE/'features.npz',allow_pickle=False) as z:base=z['base']
    p=correct(base,{target:q[:,c] for c,target in enumerate(TARGETS)},payload['thresholds'])
    metric,ledger=score(development,p);save(RESULT/'development_predictions.json',ledger)
    np.savez_compressed(CACHE/'adapter_probabilities.npz',q=q)
    save(RESULT/'comparison.json',{'metrics':metric,'selected_step':payload['step'],'thresholds':payload['thresholds'],'checkpoint_sha256':sha256(RESULT/'model.pt'),
        'probabilities_sha256':sha256(CACHE/'adapter_probabilities.npz'),'seconds':time.monotonic()-started,'website_changed':False,'final_test_opened':False})
    print('Strong model+visual adapter',metric['holds']['correct'],'/27',flush=True)


if __name__=='__main__':main()
