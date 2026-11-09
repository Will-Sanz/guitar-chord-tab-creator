"""Public weak string/fret supervision over frozen joint/board relationships."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import tarfile
import time

import cv2
import numpy as np
from chord_geometry import affine_view
from guifir_pose import GeometryEncoder,FEATURE_SIZE
from supervised_model import sha256

WORK=Path('scratch/guifir_model_20261109')
RESULTS=Path('results/guifir_geometry_2026_11_09')
ARCHITECTURE='joint_board281_to_string6_fret20_mlp128_v1'


def public_audit(audit):
    result=dict(audit);result['source_families']={s:[hashlib.sha256(name.encode()).hexdigest()for name in names]for s,names in audit['source_families'].items()};result['source_family_ids']='SHA256 of grouping names; raw source metadata stays local'
    if 'preparation_code_sha256'in result:result['preparation_file_at_completion_sha256']=result.pop('preparation_code_sha256')
    return result


def monitor_confusions(truth,pred,known):
    if truth.shape!=pred.shape or known.shape!=truth.shape or truth.ndim!=2 or truth.shape[1]!=6:raise ValueError('Invalid monitor shapes')
    if np.any((pred<-1)|(pred>19)):raise ValueError('Invalid predicted fret')
    matrix=np.zeros((6,20,21),np.int64)
    for s in range(6):
        ids=np.flatnonzero(known[:,s]);np.add.at(matrix[s],(truth[ids,s],np.where(pred[ids,s]<0,20,pred[ids,s])),1)
    assert int(matrix.sum())==int(known.sum())
    return matrix


def family(clip):
    name,index=clip.rsplit('_',1)
    if not index.isdigit():raise ValueError('Unrecognized source clip naming')
    return name.lower().removeprefix('acoustic_')


def role(clip):
    return 'valid'if int(hashlib.sha256(('581:'+family(clip)).encode()).hexdigest()[:8],16)%5==0 else'train'


def targets(row):
    a=np.asarray(row['frame_tab'])
    if a.shape!=(6,)or not np.issubdtype(a.dtype,np.integer)or np.any((a<0)|(a>20)):raise ValueError('Invalid six-string tablature')
    if row['frame_capo']!=0:raise ValueError('Only the frozen no-capo preset is supported')
    return a.clip(0,19).astype(np.int64),a!=20


def prepare():
    output=WORK/'prepared'
    if output.exists():raise FileExistsError('Keep the original prepared inputs')
    annotation=Path('scratch/guifir_access/annotations/guifir_train_coco_anno_box.jsonl');archive=Path('scratch/guifir_access/GuiFiR.tar')
    if sha256(annotation)!='4b50b3983a1222e11e590dda3fd9def1f0d8a6e7c9c010e0656afe9a1a78f3c3'or sha256(archive)!='fb41df99e239a2aaa4a2f1cb1ff00083494c6702c5289d40827e2f60ebc1ff59':raise ValueError('Pinned public data changed')
    rows=[json.loads(s)for s in annotation.open()];assert len(rows)==29051
    grouped=defaultdict(list);excluded=[]
    for r in rows:
        if r['frame_capo']!=0:continue
        targets(r);clip=r['filename'].split('/')[0]
        if Path(clip).name!=clip or not clip or clip in ('.','..'):raise ValueError('Unsafe clip path')
        grouped[clip].append(r)
    cv2.setNumThreads(2);encoder=GeometryEncoder();rng=np.random.default_rng(581)
    xs=[];ys=[];masks=[];available=[];manifest=[];reasons=Counter();native=0;started=time.perf_counter()
    videos=WORK/'train_videos';videos.mkdir(exist_ok=True)
    with tarfile.open(archive)as tar:
        members={Path(m.name).stem:m for m in tar.getmembers()if m.isfile()and m.name.endswith('.mp4')and Path(m.name).stem in grouped}
        if set(members)!=set(grouped):raise ValueError('Missing selected training clips')
        for number,(clip,source_rows)in enumerate(sorted(grouped.items())):
            member=members[clip]
            if member.size>20_000_000:raise ValueError('Unexpected source clip size')
            path=videos/(clip+'.mp4');body=tar.extractfile(member).read();digest=hashlib.sha256(body).hexdigest()
            if path.exists():
                if sha256(path)!=digest:raise ValueError('Existing training video changed')
            else:path.write_bytes(body)
            cap=cv2.VideoCapture(str(path))
            if not cap.isOpened():raise ValueError('Cannot decode selected training video')
            count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));clip_role=role(clip)
            for row in source_rows:
                index=int(Path(row['filename']).stem.rsplit('_',1)[1]);native+=1
                reason=None
                if not 0<=index<count:reason='annotation_frame_outside_video'
                boxes=[row[k].get('boxes')for k in ('hand_annotation','neck_annotation')]
                if any(b is None for b in boxes):reason='missing_released_crop_box'
                if reason:
                    excluded.append({'filename':row['filename'],'role':clip_role,'reason':reason})
                    y,mask=targets(row);xs.append(np.zeros(FEATURE_SIZE,np.float32));ys.append(y);masks.append(mask);available.append(False);reasons[reason]+=1
                    manifest.append({'source':'GuiFiR_train','clip':clip,'family':family(clip),'split':clip_role,'filename':row['filename'],'view':0,'video_sha256':digest,'available':False,'reason':reason});continue
                cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,bgr=cap.read()
                if not ok:raise ValueError('Annotated training frame cannot be decoded')
                h,w=bgr.shape[:2]
                if [w,h]!=[row['frame_width'],row['frame_height']]:raise ValueError('Annotation/video dimensions disagree')
                boxes=np.asarray(boxes,float)
                if boxes.shape!=(2,4)or not np.isfinite(boxes).all()or np.any(boxes[:,2:]<=boxes[:,:2]):raise ValueError('Invalid released crop box')
                lo=boxes[:,:2].min(0);hi=boxes[:,2:].max(0);center=(lo+hi)/2;side=max(hi-lo)*1.1
                # Square context retains the detected hand and board; no evaluation geometry is supplied.
                size=min(512,max(128,int(np.ceil(side))));matrix=np.array([[size/side,0,size/2-center[0]*size/side],[0,size/side,size/2-center[1]*size/side]],np.float32)
                rgb=cv2.warpAffine(bgr[...,::-1],matrix,(size,size),borderValue=(124,116,104))
                y,mask=targets(row)
                for view in range(2 if clip_role=='train'else 1):
                    image=rgb
                    if view:
                        image,_=affine_view(rgb,rng.uniform(-12,12),rng.uniform(.9,1),rng.uniform(-.5,.5,2));image=np.clip(image.astype(float)*rng.uniform(.85,1.15),0,255).astype(np.uint8)
                    x,ok,details=encoder.encode(image);reasons[details.get('reason')or'usable']+=1
                    xs.append(x);ys.append(y);masks.append(mask);available.append(ok);manifest.append({'source':'GuiFiR_train','clip':clip,'family':family(clip),'split':clip_role,'filename':row['filename'],'view':view,'video_sha256':digest,'available':bool(ok),'reason':details.get('reason')})
            cap.release()
            if number%20==0:print(json.dumps({'clips':number+1,'of':len(grouped),'feature_rows':len(xs),'usable':sum(available),'seconds':time.perf_counter()-started}),flush=True)
    output.mkdir();np.savez_compressed(output/'features.npz',features=np.stack(xs),targets=np.stack(ys),known=np.stack(masks),available=np.array(available,bool))
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(output/'excluded.json').write_text(json.dumps(excluded,indent=2)+'\n')
    audit={'annotation_sha256':sha256(annotation),'archive_sha256':sha256(archive),'features_sha256':sha256(output/'features.npz'),'manifest_sha256':sha256(output/'manifest.json'),'geometry_code_sha256':sha256('guifir_pose.py'),'preparation_code_sha256':sha256(__file__),'selected_native_frames':native,'unavailable_preprocessing_native_frames':len(excluded),'feature_rows':len(xs),'available':sum(available),'roles':dict(Counter(r['split']for r in manifest)),'source_families':{s:sorted({r['family']for r in manifest if r['split']==s})for s in ('train','valid')},'reasons':dict(reasons),'seconds':time.perf_counter()-started,'limits':'Official train only, song-family split; person independence unknown. Sparse pseudo tablature. Source-index strings; physical orientation not independently verified. Relative visible fret intervals are not absolute fret calibration.'}
    assert not(set(audit['source_families']['train'])&set(audit['source_families']['valid']))
    (output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');(RESULTS/'data_audit.json').write_text(json.dumps(public_audit(audit),indent=2)+'\n');print(json.dumps(public_audit(audit)),flush=True)


def network():
    from torch import nn
    return nn.Sequential(nn.Linear(FEATURE_SIZE,128),nn.ReLU(),nn.Linear(128,120))


def weighted_loss(logits,y,known,weights):
    import torch
    values=torch.nn.functional.cross_entropy(logits.reshape(-1,20),y.reshape(-1),reduction='none').reshape(-1,6)
    return (values*known*weights).sum(),(known*weights).sum()


def train():
    import torch
    from supervised_train import seed_all,cpu_state
    if (RESULTS/'relationships.pt').exists():raise FileExistsError('Retain the first relationship fit')
    seed_all(581);torch.set_num_threads(2);p=WORK/'prepared';audit=json.loads((p/'audit.json').read_text())
    if sha256(p/'features.npz')!=audit['features_sha256']or sha256(p/'manifest.json')!=audit['manifest_sha256']:raise ValueError('Prepared features changed')
    rows=json.loads((p/'manifest.json').read_text())
    published_audit=public_audit(audit);(RESULTS/'data_audit.json').write_text(json.dumps(published_audit,indent=2)+'\n')
    with np.load(p/'features.npz',allow_pickle=False)as z:x=z['features'];y=z['targets'];known=z['known'];ok=z['available']
    if x.shape!=(len(rows),FEATURE_SIZE)or y.shape!=(len(rows),6)or known.shape!=y.shape or ok.shape!=(len(rows),)or known.dtype!=bool or ok.dtype!=bool or not np.isfinite(x).all()or np.any((y<0)|(y>19)):raise ValueError('Invalid prepared relationship arrays')
    import csv
    official={r['clip_id']:r['split']for r in csv.DictReader(Path('scratch/guifir_access/metadata/split.csv').open())}
    if any(official.get(r['clip'])!='train'for r in rows):raise ValueError('Official reserve entered training preparation')
    ti=np.array([i for i,r in enumerate(rows)if r['split']=='train'and ok[i]]);vi=np.array([i for i,r in enumerate(rows)if r['split']=='valid'])
    if len(ti)<500 or len(vi)<100:raise ValueError('Insufficient usable training/monitoring geometry')
    mean=x[ti].mean(0);std=x[ti].std(0).clip(.01);features=torch.from_numpy(((x-mean)/std).clip(-12,12).astype(np.float32));truth=torch.from_numpy(y);masks=torch.from_numpy(known)
    group_counts=Counter(rows[i]['family']for i in ti);gw=np.array([1/group_counts[rows[i]['family']]for i in ti],np.float32);gw/=gw.mean()
    counts=np.stack([np.bincount(y[ti,s],weights=gw*known[ti,s],minlength=20)for s in range(6)])
    class_weights=np.clip(counts.sum(1,keepdims=True)/(20*np.maximum(counts,1)),.25,4).astype(np.float32)
    train_weights=class_weights[np.arange(6)[None],y[ti]]*gw[:,None];normalizer=float((train_weights*known[ti]).sum()/len(ti));baseline=counts.argmax(1)
    if normalizer<=0 or not known[vi].any():raise ValueError('No known training/monitoring targets')
    model=network();optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001);rng=np.random.default_rng(581);history=[];best=float('inf');started=time.perf_counter()
    for epoch in range(1,31):
        model.train();order=rng.permutation(len(ti));total=0.
        for start in range(0,len(order),256):
            pos=order[start:start+256];ids=ti[pos];a=model(features[ids]).reshape(-1,6,20);numerator,_=weighted_loss(a,truth[ids],masks[ids],torch.from_numpy(train_weights[pos]));value=numerator/(len(ids)*normalizer)
            if not torch.isfinite(value):raise ValueError('Nonfinite relationship loss')
            optimizer.zero_grad(set_to_none=True);value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();total+=float(value.detach())*len(ids)
        record={'epoch':epoch,'training_loss':total/len(ti),'seconds':time.perf_counter()-started}
        if epoch%10==0:
            model.eval()
            with torch.inference_mode():
                logits=model(features[vi]).reshape(-1,6,20);logits[~torch.from_numpy(ok[vi])]=0
                weights=torch.from_numpy(class_weights[np.arange(6)[None],y[vi]]);num,den=weighted_loss(logits,truth[vi],masks[vi],weights);loss=float(num/den)
                pred=logits.argmax(2).numpy();pred[~ok[vi]]=-1;mask=known[vi];correct=(pred==y[vi])&mask
                error=np.where(ok[vi,None],np.abs(pred-y[vi]),20)
                record.update(validation_loss=loss,known_string_targets=int(mask.sum()),correct_known_strings=int(correct.sum()),known_string_accuracy=float(correct.sum()/mask.sum()),mean_fret_error_missing_as20=float((error*mask).sum()/mask.sum()),most_common_fret_accuracy=float(((y[vi]==baseline)&mask).sum()/mask.sum()),monitor_geometry_available=int(ok[vi].sum()),monitor_rows=len(vi))
                if loss<best:
                    best=loss;meta={'architecture':ARCHITECTURE,'selected_epoch':epoch,'features':FEATURE_SIZE,'mean':mean.tolist(),'std':std.tolist(),'validation':record,'data':published_audit,'train_usable_views':len(ti),'code_sha256':sha256(__file__),'pose_code_sha256':sha256('guifir_pose.py'),'class_weights':class_weights.tolist(),'seed':581,'limits':'Weak played-string fret labels, unknown unplayed strings; source-index output, not verified contact points or calibrated physical strings.'}
                    torch.save({'metadata':meta,'state_dict':cpu_state(model)},RESULTS/'relationships.pt')
                    (RESULTS/'relationship_selection.json').write_text(json.dumps({**meta,'checkpoint_sha256':sha256(RESULTS/'relationships.pt'),'official_split_sha256':sha256('scratch/guifir_access/metadata/split.csv')},indent=2)+'\n')
                    logs=logits.log_softmax(2).gather(2,truth[vi,:,None]).squeeze(2).numpy()
                    ledger=[{**rows[i],'targets':y[i].tolist(),'known':known[i].tolist(),'prediction':pr.tolist(),'baseline':baseline.tolist(),'true_log_probabilities':lp.tolist()}for i,pr,lp in zip(vi,pred,logs)]
                    private=WORK/'monitor_predictions.json';private.write_text(json.dumps(ledger,indent=2)+'\n')
                    # GuiFiR forbids annotation redistribution; publish aggregate counts, retain raw-target ledgers locally.
                    (RESULTS/'monitor_metrics.json').write_text(json.dumps({'selected_epoch':epoch,'confusions':monitor_confusions(y[vi],pred,known[vi]).tolist(),'true_fret_labels':list(range(20)),'prediction_columns':list(range(20))+['missing'],'baseline_frets':baseline.tolist(),'weighted_loss_numerator':float(num),'weighted_loss_denominator':float(den),'metrics':record,'private_ledger_sha256':sha256(private),'private_ledger_in_git':False},indent=2)+'\n')
        history.append(record);(RESULTS/'relationship_history.json').write_text(json.dumps(history,indent=2)+'\n');print(json.dumps(record),flush=True)


class RelationshipPredictor:
    ARCHITECTURE=ARCHITECTURE

    def __init__(self,path,pose_only=False):
        import torch
        payload=torch.load(path,map_location='cpu',weights_only=True);self.metadata=payload['metadata']
        if self.metadata['architecture']!=self.ARCHITECTURE:raise ValueError('Unsupported relationship checkpoint')
        if not all(isinstance(v,torch.Tensor)and torch.isfinite(v).all()for v in payload['state_dict'].values()):raise ValueError('Invalid relationship parameters')
        self.model=network();self.model.load_state_dict(payload['state_dict'],strict=True);self.model.eval();self.encoder=GeometryEncoder();self.pose_only=pose_only
        self.mean=np.asarray(self.metadata['mean'],np.float32);self.std=np.asarray(self.metadata['std'],np.float32)
        if self.mean.shape!=(FEATURE_SIZE,)or not np.isfinite(self.mean).all()or self.std.shape!=self.mean.shape or not np.isfinite(self.std).all()or np.any(self.std<=0):raise ValueError('Invalid feature normalization')

    def encode(self,rgb):
        import torch
        x,ok,details=self.encoder.encode(rgb)
        with torch.inference_mode():p=self.model(torch.from_numpy(((x-self.mean)/self.std).clip(-12,12))[None]).reshape(6,20).softmax(1).numpy()
        values=x if self.pose_only else np.r_[x,p.ravel()].astype(np.float32)
        return values,ok,{'geometry':details,'fret_probabilities':p.tolist(),'source_string_order':'as released; physical low/high E orientation unverified','contacts_verified':False}

    def features(self,rgb,detector=None):
        x,ok,_=self.encode(rgb);return x,ok


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','train']);a=p.parse_args();prepare()if a.command=='prepare'else train()
