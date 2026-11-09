"""Whole-session expansion of the frozen joint/contact pilot; original code stays intact."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import tarfile
import time
import urllib.request

import cv2
import numpy as np
from chord_geometry import affine_view,transform_points
from joint_contact_data import read_annotation,project,crop_hand
from joint_contact_model import network,loss,load_data,Predictor,ARCHITECTURE
from supervised_model import sha256

ROOT=Path('scratch/joint_contact_20261109/expanded')


def contact_terms(logits,truth,known,positive_weights):
    import torch
    values=torch.nn.functional.binary_cross_entropy_with_logits(logits,truth,reduction='none',pos_weight=positive_weights)
    return (values*known).sum(),known.sum()


def prepare_recording(archive,spec,output):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    if sha256(archive)!=spec['sha256']:raise ValueError('Publisher archive checksum mismatch')
    base=Path(spec['path']).stem+'/'
    images=[];points=[];valid=[];contacts=[];known=[];rows=[];skipped=0
    with tarfile.open(archive)as tar:
        members={m.name:m for m in tar.getmembers()if m.isfile()}
        def read(name):
            member=members[base+name]
            if member.size>15_000_000:raise ValueError('Unexpected annotation/image size')
            return tar.extractfile(member).read()
        labels={int(k):v for k,v in json.loads(read('processed_data/finger_contact/annotations.json')).items()}
        cameras=[f'cam{i:02d}'for i in (1,5,9,13)if base+f'processed_data/camera_params/cam{i:02d}/rgb.npz'in members]
        if len(cameras)<3:raise ValueError('Insufficient declared exocentric camera views')
        for camera in cameras:
            with np.load(io.BytesIO(read(f'processed_data/camera_params/{camera}/rgb.npz')),allow_pickle=False)as z:
                ids=z['frame_ids'];matrices=z['world_to_camera'];intrinsics=z['intrinsics']
            step=6 if spec['split']=='valid'else 3
            for i,frame in enumerate(ids):
                frame=int(frame)
                if frame>300 or (frame-1)%step or frame not in labels:continue
                pose_name=f'processed_data/hand_pose3d/{frame:05d}.npy';image_name=f'exo/{camera}/images/{frame:05d}.jpg'
                if base+pose_name not in members or base+image_name not in members:skipped+=1;continue
                pose=read_annotation(read(pose_name),4)
                rgb=cv2.imdecode(np.frombuffer(read(image_name),np.uint8),cv2.IMREAD_COLOR)[...,::-1].copy()
                for side,p in pose.items():
                    xy=project(p,matrices[i],intrinsics[i]);result=crop_hand(rgb,xy[:,:2],xy[:,2])
                    if result is None:skipped+=1;continue
                    image,xy,mask,matrix=result
                    keys=[side+'_'+f for f in ('thumb','index','middle','ring','pinky')];k=[key in labels[frame]for key in keys];c=[labels[frame].get(key,False)for key in keys]
                    if not all(type(v)is bool for v in c):raise ValueError('Nonboolean contact label')
                    images.append(image);points.append(xy);valid.append(mask);contacts.append(c);known.append(k)
                    rows.append({'source':'Contact4D','session':spec['session'],'frame':frame,'camera':camera,'side':side,'split':spec['split'],'image':base+image_name,'matrix':matrix.tolist()})
    if not images:raise ValueError('No usable hand references')
    output.mkdir(parents=True)
    np.savez_compressed(output/'inputs.npz',images=np.stack(images),points=np.stack(points),valid=np.stack(valid),contacts=np.array(contacts,np.float32),contact_valid=np.array(known,bool))
    (output/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
    provenance={'source':spec,'inputs_sha256':sha256(output/'inputs.npz'),'manifest_sha256':sha256(output/'manifest.json'),'crops':len(rows),'native_times':len({r['frame']for r in rows}),'skipped':skipped,'limit':'Whole-session separation, unknown person overlap. Camera views/hands are correlated; no guitar pixel joints or exact press-to-string GT.'}
    (output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n');return provenance


def acquire(manifest,root=ROOT):
    root=Path(root);root.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2)
    specs=json.loads(Path(manifest).read_text())
    def one(spec):
        output=root/f"session_{spec['session']:02d}";temporary=root/f"owned_session_{spec['session']:02d}.tar.part"
        if output.exists():
            meta=json.loads((output/'provenance.json').read_text())
            if meta['source']!=spec or sha256(output/'inputs.npz')!=meta['inputs_sha256']:raise ValueError('Existing prepared source changed')
            return meta
        url=f"https://huggingface.co/datasets/Jyun-Ting/Contact4D/resolve/{spec['revision']}/{spec['path']}?download=true"
        for attempt in range(3):
            try:
                digest=hashlib.sha256();received=0
                with urllib.request.urlopen(url,timeout=120)as response,temporary.open('wb')as f:
                    for block in iter(lambda:response.read(4*1024*1024),b''):
                        received+=len(block)
                        if received>spec['bytes']:raise ValueError('Archive exceeds pinned length')
                        digest.update(block);f.write(block)
                if received!=spec['bytes']or digest.hexdigest()!=spec['sha256']:raise ValueError('Archive length/checksum mismatch')
                break
            except Exception:
                if attempt==2:raise
                time.sleep(2**attempt)
        print(json.dumps({'session':spec['session'],'verified_archive_bytes':received}),flush=True)
        meta=prepare_recording(temporary,spec,output)
        # These are agent-created staging archives; verified crops/manifests are retained.
        temporary.unlink();print(json.dumps({'prepared':spec['session'],'crops':meta['crops'],'split':spec['split']}),flush=True);return meta
    with ThreadPoolExecutor(max_workers=2)as pool:
        results=list(pool.map(one,specs))
    (root/'acquisition.json').write_text(json.dumps(results,indent=2)+'\n')


def train(data,output,initial):
    import torch
    from supervised_train import seed_all,cpu_state
    seed_all(581);torch.set_num_threads(2);torch.use_deterministic_algorithms(True,warn_only=True)
    if not torch.backends.mps.is_available():raise RuntimeError('This frozen expansion preset requires the benchmarked MPS device')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if (output/'pose.pt').exists():raise FileExistsError('Retain first expanded checkpoint')
    images,points,valid,contacts,known,rows,provenance=load_data(data)
    # Keep the old pilot's monitoring frames out of this new whole-session selection.
    ti=np.array([i for i,r in enumerate(rows)if r['split']=='train'])
    vi=np.array([i for i,r in enumerate(rows)if r['split']=='valid'and(r.get('session')==2 or r['source']!='Contact4D')])
    assert not any(r.get('session')==2 and r['split']=='train'for r in rows)
    if len(ti)<3000 or len(vi)<100:raise ValueError('Expansion did not supply enough data')
    family=np.array([int(r['source']!='Contact4D')for r in rows])
    family_weight=np.ones(len(rows),np.float32)
    for ids in (ti,vi):
        counts=np.bincount(family[ids],minlength=2)
        if np.any(counts==0):raise ValueError('Both supervised domains are required')
        family_weight[ids]=len(ids)/(2*counts[family[ids]])
    weighted_known=known[ti]*family_weight[ti,None]
    known_per_training_row=float(weighted_known.sum()/len(ti))
    pos=(contacts[ti]*weighted_known).sum(0);neg=((1-contacts[ti])*weighted_known).sum(0);balance=np.clip(neg/np.maximum(pos,1),.25,4).astype(np.float32)
    weights=torch.from_numpy(balance).to('mps');model=Predictor(initial).model.to('mps');optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
    def objective(a,b,p,v,c,k):
        joints=loss(a,b,p,v,c,torch.zeros_like(k))
        press,_=contact_terms(b,c,k,weights)
        return joints+.2*press/(len(p)*known_per_training_row)
    rng=np.random.default_rng(581);history=[];best=float('inf');started=time.perf_counter()
    for epoch in range(1,7):
        model.train();total=0.;order=rng.permutation(ti)
        for s in range(0,len(order),16):
            ids=order[s:s+16];xs=[];ys=[]
            for i in ids:
                rgb,m=affine_view(images[i],rng.uniform(-15,15),rng.uniform(.9,1),rng.uniform(-1,1,2));xs.append(np.clip(rgb.astype(float)*rng.uniform(.8,1.2),0,255).astype(np.uint8));ys.append(transform_points(points[i],m))
            x=torch.from_numpy(np.stack(xs).transpose(0,3,1,2).copy()).float().to('mps')/255
            args=[torch.from_numpy(t).to('mps')for t in (np.stack(ys).astype(np.float32),valid[ids],contacts[ids],known[ids]*family_weight[ids,None])]
            optimizer.zero_grad(set_to_none=True);a,b=model(x);value=objective(a,b,*args)
            if not torch.isfinite(value):raise ValueError('Nonfinite expanded loss')
            value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();total+=float(value.detach().cpu())*len(ids)
        record={'epoch':epoch,'loss':total/len(ti),'seconds':time.perf_counter()-started}
        if epoch%2==0:
            model.eval();joint_sum=0.;joint_count=0;press_sum=0.;press_count=0.;distances=[];counts=np.zeros(3,int)
            with torch.inference_mode():
                for s in range(0,len(vi),8):
                    ids=vi[s:s+8];x=torch.from_numpy(images[ids].transpose(0,3,1,2).copy()).float().to('mps')/255
                    p,v,c,k=[torch.from_numpy(t).to('mps')for t in (points[ids],valid[ids],contacts[ids],known[ids]*family_weight[ids,None])];a,b=model(x)
                    n=int(v.sum().cpu());joint_sum+=float(loss(a,b,p,v,c,torch.zeros_like(k)).cpu())*n;joint_count+=n
                    numerator,denominator=contact_terms(b,c,k,weights);press_sum+=float(numerator.cpu());press_count+=float(denominator.cpu())
                    indices=a.flatten(2).argmax(2).cpu().numpy();xy=np.stack((indices%128,indices//128),-1);error=np.linalg.norm(xy-points[ids],axis=2);distances.extend(error[valid[ids]].tolist())
                    predicted=b.sigmoid().cpu().numpy()>=.5;truth=contacts[ids].astype(bool);mask=known[ids];counts+=[np.sum(predicted&truth&mask),np.sum(predicted&~truth&mask),np.sum(~predicted&truth&mask)]
            d=np.array(distances);record.update(validation_loss=joint_sum/max(joint_count,1)+.2*press_sum/max(press_count,1),joint_error_px=float(d.mean()),joint_hits_5px=int((d<=5).sum()),joint_references=len(d),contact_tp_fp_fn=counts.tolist())
            if record['validation_loss']<best:
                best=record['validation_loss'];meta={'architecture':ARCHITECTURE,'size':128,'selected_epoch':epoch,'seed':581,'device':'MPS','determinism':'Seeded; unsupported deterministic GPU operations warn rather than fail','data':provenance,'initial_sha256':sha256(initial),'code_sha256':sha256(__file__),'validation':record,'contact_pos_weights':balance.tolist(),'training_rows':len(ti),'validation_rows':len(vi)}
                torch.save({'metadata':meta,'state_dict':cpu_state(model)},output/'pose.pt')
        history.append(record);(output/'history.json').write_text(json.dumps(history,indent=2)+'\n');print(json.dumps(record),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['acquire','train']);p.add_argument('--manifest',default='data/joint_contact_20261109/expanded_source_files.json');p.add_argument('--data',nargs='+');p.add_argument('--output',default='results/joint_contact_expanded_2026_11_09');p.add_argument('--initial',default='results/joint_contact_2026_11_09/pose.pt');a=p.parse_args()
    acquire(a.manifest)if a.command=='acquire'else train(a.data,a.output,a.initial)
