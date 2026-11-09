"""Experimental 21-joint U-Net with separately supervised fingertip contact."""
import json
from pathlib import Path
import time

import cv2
import numpy as np
from chord_geometry import affine_view, transform_points, semantic_features
from finger_fret_named import single_peak
from finger_fret_pose import network as assignment_network, heatmaps
from supervised_model import sha256

ARCHITECTURE = 'assignment_unet16_joints21_contact5_spatial128_v1'


def network(assignment=None):
    import torch
    from torch import nn
    class JointContact(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = assignment_network()
            self.backbone.output[0] = nn.Conv2d(16, 21, 3, padding=1, bias=False)
            if assignment:
                self.backbone.load_state_dict(torch.load(assignment, map_location='cpu', weights_only=True), strict=True)
            self.joints = self.backbone.output[0]; self.backbone.output = nn.Identity()
            self.contact = nn.Linear(16, 5)
        def forward(self, x):
            features = self.backbone(x)
            return self.joints(features), self.contact(features.mean((2, 3)))
    return JointContact()


def loss(logits, present, target, valid, contacts, contact_valid):
    import torch
    maps, mask = heatmaps(target[:, :, None], valid[:, :, None])
    maps = maps.flatten(2); maps = maps / maps.sum(2, keepdim=True).clamp_min(1e-8)
    joint = -(maps * logits.flatten(2).log_softmax(2)).sum(2)
    joint = (joint * valid).sum() / valid.sum().clamp_min(1)
    press = torch.nn.functional.binary_cross_entropy_with_logits(present, contacts, reduction='none')
    press = (press * contact_valid).sum() / contact_valid.sum().clamp_min(1)
    return joint + .2 * press


def load_data(paths):
    images, points, valid, contacts, contact_valid, rows, provenance = [], [], [], [], [], [], []
    for path in paths:
        path = Path(path); meta = json.loads((path / 'provenance.json').read_text())
        if sha256(path / 'inputs.npz') != meta['inputs_sha256'] or sha256(path / 'manifest.json') != meta['manifest_sha256']:
            raise ValueError('Joint/contact inputs changed')
        manifest = json.loads((path / 'manifest.json').read_text())
        with np.load(path / 'inputs.npz', allow_pickle=False) as z:
            arrays = [z[k] for k in ('images', 'points', 'valid', 'contacts', 'contact_valid')]
        n=len(manifest)
        if [a.shape for a in arrays] != [(n,128,128,3),(n,21,2),(n,21),(n,5),(n,5)]:raise ValueError('Mismatched annotation shapes')
        if arrays[0].dtype != np.uint8 or arrays[2].dtype != bool or arrays[4].dtype != bool or not all(np.isfinite(a).all() for a in arrays):raise ValueError('Invalid joint/contact arrays')
        if not np.isin(arrays[3],[0,1]).all():raise ValueError('Contact labels must be binary; missing labels need false masks')
        ids = [i for i, r in enumerate(manifest) if r['split'] != 'reserve']
        for output, values in zip((images, points, valid, contacts, contact_valid), arrays):output.append(values[ids])
        rows.extend(manifest[i] for i in ids); provenance.append(meta)
    return (*[np.concatenate(a) for a in (images, points, valid, contacts, contact_valid)], rows, provenance)


def train(paths, output, assignment):
    import torch
    from supervised_train import seed_all, cpu_state
    output = Path(output)
    if (output / 'pose.pt').exists(): raise FileExistsError('Retain first trained checkpoint')
    output.mkdir(parents=True, exist_ok=True); seed_all(581); torch.set_num_threads(2); cv2.setNumThreads(2)
    images, points, valid, contacts, contact_valid, rows, provenance = load_data(paths)
    model = network(assignment); optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    ti = np.array([i for i,r in enumerate(rows) if r['split']=='train']);vi = np.array([i for i,r in enumerate(rows) if r['split']=='valid'])
    rng=np.random.default_rng(581); history=[];best=float('inf');start=time.perf_counter()
    for epoch in range(1,13):
        model.train();total=0.;order=rng.permutation(ti)
        for s in range(0,len(order),16):
            ids=order[s:s+16];xs=[];ys=[]
            for i in ids:
                rgb,matrix=affine_view(images[i],rng.uniform(-15,15),rng.uniform(.9,1),rng.uniform(-1,1,2))
                xs.append(np.clip(rgb.astype(float)*rng.uniform(.8,1.2),0,255).astype(np.uint8));ys.append(transform_points(points[i],matrix))
            x=torch.from_numpy(np.stack(xs).transpose(0,3,1,2).copy()).float()/255
            optimizer.zero_grad(set_to_none=True);a,b=model(x)
            value=loss(a,b,torch.from_numpy(np.stack(ys)).float(),torch.from_numpy(valid[ids]),torch.from_numpy(contacts[ids]),torch.from_numpy(contact_valid[ids]))
            if not torch.isfinite(value):raise ValueError('Nonfinite joint/contact loss')
            value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();total+=float(value.detach())*len(ids)
        record={'epoch':epoch,'loss':total/len(ti),'seconds':time.perf_counter()-start}
        if epoch%4==0:
            model.eval();vl=0.;error=[];hits=[];press_counts=np.zeros(3,int)
            with torch.inference_mode():
                for s in range(0,len(vi),8):
                    ids=vi[s:s+8];x=torch.from_numpy(images[ids].transpose(0,3,1,2).copy()).float()/255;a,b=model(x)
                    vl+=float(loss(a,b,torch.from_numpy(points[ids]),torch.from_numpy(valid[ids]),torch.from_numpy(contacts[ids]),torch.from_numpy(contact_valid[ids])))*len(ids)
                    location=a.flatten(2).argmax(2).numpy();xy=np.stack((location%128,location//128),-1)
                    distance=np.linalg.norm(xy-points[ids],axis=2);error.extend(distance[valid[ids]].tolist());hits.extend((distance[valid[ids]]<=5).tolist())
                    pred=b.sigmoid().numpy()>=.5;truth=contacts[ids].astype(bool);mask=contact_valid[ids]
                    press_counts += [np.sum(pred&truth&mask),np.sum(pred&~truth&mask),np.sum(~pred&truth&mask)]
            record.update(validation_loss=vl/len(vi),joint_error_px=float(np.mean(error)),joint_hits_5px=int(sum(hits)),joint_references=len(hits),contact_tp_fp_fn=press_counts.tolist())
            if record['validation_loss']<best:
                best=record['validation_loss'];meta={'architecture':ARCHITECTURE,'selected_epoch':epoch,'size':128,'joint_order':'Source toolkit: wrist 0, tips 4/8/12/16/20','data':provenance,'assignment_sha256':sha256(assignment),'code_sha256':sha256(__file__),'validation':record,'seed':581,'threads':2}
                torch.save({'metadata':meta,'state_dict':cpu_state(model)},output/'pose.pt')
        history.append(record);(output/'history.json').write_text(json.dumps(history,indent=2)+'\n');print(json.dumps(record),flush=True)


class Predictor:
    def __init__(self,path):
        import torch
        payload=torch.load(path,map_location='cpu',weights_only=True)
        if payload['metadata']['architecture']!=ARCHITECTURE or not all(torch.isfinite(v).all()for v in payload['state_dict'].values()):raise ValueError('Invalid joint/contact checkpoint')
        self.model=network();self.model.load_state_dict(payload['state_dict'],strict=True);self.model.eval();self.metadata=payload['metadata']

    def predict(self,rgb):
        import torch
        if rgb.shape!=(128,128,3) or rgb.dtype!=np.uint8:raise ValueError('Expected 128px hand field')
        with torch.inference_mode():
            a,b=self.model(torch.from_numpy(rgb.transpose(2,0,1).copy())[None].float()/255)
            probability=(a.flatten(2).softmax(2).reshape_as(a)*(2*np.pi*1.5**2)).clamp_max(1).numpy()[0]
        return np.stack([single_peak(p) for p in probability]),b.sigmoid().numpy()[0]

    def features(self,rgb,detector):
        from chord_geometry import mediapipe_points
        from joint_contact_data import crop_hand
        points=mediapipe_points(rgb,detector)
        field=crop_hand(rgb,points,np.ones(21)) if points is not None else None
        if field is None:return np.zeros(81,np.float32),False
        canvas,_,_,matrix=field;xy,contact=self.predict(canvas)
        inverse=cv2.invertAffineTransform(matrix);native=transform_points(xy[:,:2],inverse)
        base=semantic_features(native,rgb)
        # Spatial peak mass is not a calibrated visibility probability.
        available=bool(base[-1])
        return np.r_[base[:75],contact,available].astype(np.float32),available


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',nargs='+',required=True);parser.add_argument('--output',required=True);parser.add_argument('--assignment',required=True)
    args=parser.parse_args();train(args.data,args.output,args.assignment)
