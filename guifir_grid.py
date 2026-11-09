"""Fixed, pre-score refinement using actual visible fret intervals from cached joints."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
from chord_geometry import affine_view
from guifir_pose import GeometryEncoder,board_relationships
from guifir_relationships import RelationshipPredictor,public_audit

WORK=Path('scratch/guifir_grid_20261109')
RESULTS=Path('results/guifir_grid_geometry_2026_11_09')


def interval_coordinates(values,wires):
    wires=np.asarray(wires,float);values=np.asarray(values,float)
    if len(wires)<2 or not np.isfinite(wires).all()or np.any(np.diff(wires)<=0):raise ValueError('Expected ordered distinct fret wires')
    i=np.searchsorted(wires,values).clip(1,len(wires)-1)
    return i-1+(values-wires[i-1])/(wires[i]-wires[i-1])


def refine(features,details):
    result=features.copy();xy=result[62:104].reshape(21,2).copy();wires=np.asarray(details['wires'],float);refined=False
    if len(wires)>=3:
        relative=(wires-details['origin'][0])/details['gap'];gaps=np.diff(relative)
        slope=float(np.polyfit(np.arange(len(gaps)),np.log(gaps),1)[0])
        # Larger neighboring gaps tend toward the nut; this is an estimate, not numbered calibration.
        q=interval_coordinates(xy[:,0],relative)
        if slope>.005:q=len(relative)-1-q;result[-6:-4]*=-1
        xy[:,0]=q;refined=True
    result[62:104]=xy.ravel().clip(-12,30)
    cells=np.array([(f-.5,s)for s in range(6)for f in range(20)])
    d=((xy[[8,12,16,20],None]-cells[None])/[.6,.7])**2
    occupancy=(np.exp(-d.sum(2)/2)*result[104:125][[8,12,16,20],None]).max(0).reshape(6,20)
    occupancy[:,0]=0 # An open string has no finger-pad contact cell.
    result[155:275]=occupancy.ravel();result[-1]=float(refined)
    assert np.isfinite(result).all()
    return result,refined


def hand_fret_profile(rgb,points):
    """Fit board evidence near the fingers, joining fret fragments across strings."""
    h,w=rgb.shape[:2];resize=min(1.,512/max(h,w));small=cv2.resize(rgb,(max(2,round(w*resize)),max(2,round(h*resize))))
    lines=cv2.createLineSegmentDetector().detect(cv2.cvtColor(small,cv2.COLOR_RGB2GRAY))[0]
    if lines is None:return None
    lines=lines.reshape(-1,2,2)/resize;delta=lines[:,1]-lines[:,0];length=np.linalg.norm(delta,axis=1);mid=lines.mean(1);angle=np.arctan2(delta[:,1],delta[:,0])%np.pi
    center=np.median(points[[8,12,16],:2],axis=0);palm=max(float(np.linalg.norm(points[5,:2]-points[17,:2])),float(np.linalg.norm(points[9,:2]-points[0,:2]))*.5,8)
    best=None
    for theta in np.linspace(0,np.pi,36,endpoint=False):
        u=np.array([np.cos(theta),np.sin(theta)]);v=np.array([-u[1],u[0]]);distance=np.abs((mid-center)@v);parallel=(np.abs((angle-theta+np.pi/2)%np.pi-np.pi/2)<np.deg2rad(10))&(length>=4)&(distance<=palm)
        if parallel.sum()<2:continue
        endpoints=lines[parallel].reshape(-1,2)@u;span=float(endpoints.max()-endpoints.min());weight=length*np.exp(-.5*(distance/(palm*.5))**2);score=float(weight[parallel].sum()*min(span/(palm*3),1))
        if best is None or score>best[0]:best=score,parallel,weight
    if best is None:return None
    _,parallel,weight=best;theta=np.angle(np.sum(weight[parallel]*np.exp(2j*angle[parallel])))/2;u=np.array([np.cos(theta),np.sin(theta)])
    if u[0]<0:u=-u
    v=np.array([-u[1],u[0]])
    weights=weight[parallel];ys=mid[parallel]@v;order=np.argsort(ys);cumulative=np.cumsum(weights[order]);y0,y1=np.interp(np.array([.07,.93])*cumulative[-1],cumulative,ys[order]);width=float(y1-y0)
    xs=lines[parallel].reshape(-1,2)@u;x0,x1=np.quantile(xs,[.03,.97])
    if width<3 or x1-x0<12:return None
    mx=mid@u;my=mid@v;perp=(np.abs((angle-theta)%np.pi-np.pi/2)<np.deg2rad(15))&(length>=max(2,width*.06))&(my>=y0-width*.2)&(my<=y1+width*.2)&(mx>=x0)&(mx<=x1)
    groups=[]
    for i in np.flatnonzero(perp)[np.argsort(mx[perp])]:
        if not groups or mx[i]-np.mean(mx[groups[-1]])>max(2,width*.04):groups.append([i])
        else:groups[-1].append(int(i))
    wires=[]
    for ids in groups:
        sy=lines[ids].reshape(-1,2)@v
        if sy.max()-sy.min()>=width*.35 and length[ids].sum()>=width*.35:wires.append(float(np.average(mx[ids],weights=length[ids])))
    if len(wires)<3:
        # Direct grayscale ridge fitting survives intersections where LSD returns no perpendicular fragments.
        nx=max(16,min(1024,int(np.ceil(x1-x0))));ny=max(8,min(128,int(np.ceil(width))));lx=np.linspace(x0,x1,nx);ly=np.linspace(y0,y1,ny)
        grid=lx[None,:,None]*u+ly[:,None,None]*v;gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        strip=cv2.remap(gray,grid[...,0].astype(np.float32),grid[...,1].astype(np.float32),cv2.INTER_LINEAR).astype(np.float32)
        residual=np.abs(strip-cv2.GaussianBlur(strip,(0,1),2));ridge=np.median(residual,axis=0);median=float(np.median(ridge));mad=float(np.median(np.abs(ridge-median)))
        peaks=np.flatnonzero((ridge>=cv2.dilate(ridge[None],np.ones((1,5),np.uint8))[0])&(ridge>=max(3,median+2*mad)))
        peaks=peaks[np.argsort(-ridge[peaks],kind='stable')[:24]];wires=sorted(float(lx[i])for i in peaks)
    gap=float(np.median(np.diff(wires)))if len(wires)>=2 else (x1-x0)/12
    if gap<2:gap=(x1-x0)/12
    return {'axis':u.tolist(),'origin':[float(x0),float(y0)],'width':width,'gap':gap,'wires':wires,'parallel_fraction':float(parallel.sum()/len(lines))}


def refined_features(rgb,features,old_details):
    xy=features[62:104].reshape(21,2);u=np.asarray(old_details['axis']);v=np.array([-u[1],u[0]])
    a=xy[:,0]*old_details['gap']+old_details['origin'][0];b=xy[:,1]*old_details['width']/5+old_details['origin'][1]
    points=np.c_[a[:,None]*u+b[:,None]*v,features[104:125]];profile=hand_fret_profile(rgb,points)
    if profile is None:return refine(features,old_details)
    u=np.asarray(profile['axis']);v=np.array([-u[1],u[0]]);xy=np.c_[(points[:,:2]@u-profile['origin'][0])/profile['gap'],(points[:,:2]@v-profile['origin'][1])/profile['width']*5]
    base=features.copy();base[62:104]=xy.ravel().clip(-12,30);base[125:155]=(xy[[4,8,12,16,20],1,None]-np.arange(6)[None]).ravel().clip(-12,12)
    base[-6:]=[u[0],u[1],profile['width']/max(rgb.shape[:2]),profile['gap']/max(rgb.shape[:2]),min(len(profile['wires']),20)/20,profile['parallel_fraction']]
    return refine(base,profile)


class RefinedEncoder(GeometryEncoder):
    def encode(self,rgb):
        values,ok,details=super().encode(rgb)
        if ok:values,applied=refined_features(rgb,values,details);details['actual_interval_refinement']=applied
        return values,ok,details


class RefinedPredictor(RelationshipPredictor):
    ARCHITECTURE='joint_board_actual_intervals281_to_string6_fret20_mlp128_v1'

    def __init__(self,path,pose_only=False):
        super().__init__(path,pose_only);self.encoder=RefinedEncoder()


def prepare():
    from supervised_model import sha256
    source=Path('scratch/guifir_model_20261109/prepared');out=WORK/'prepared'
    if out.exists():raise FileExistsError('Keep the first refined features')
    meta=json.loads((source/'audit.json').read_text());rows=json.loads((source/'manifest.json').read_text())
    if sha256(source/'features.npz')!=meta['features_sha256']or sha256(source/'manifest.json')!=meta['manifest_sha256']:raise ValueError('Original features changed')
    with np.load(source/'features.npz',allow_pickle=False)as z:arrays={k:z[k]for k in z.files}
    original=arrays['features'];values=original.copy();available=arrays['available'];byname={r['filename']:r for r in map(json.loads,Path('scratch/guifir_access/annotations/guifir_train_coco_anno_box.jsonl').open())if r['frame_capo']==0}
    rng=np.random.default_rng(581);cap=None;clip=None;image=None;count=Counter();start=time.perf_counter();cv2.setNumThreads(2)
    dummy=np.c_[np.arange(21)+100,np.arange(21)+100,np.ones(21)].astype(np.float32)
    try:
        for i,row in enumerate(rows):
            if row['view']==0:
                raw=byname[row['filename']];boxes=[raw[k].get('boxes')for k in ('hand_annotation','neck_annotation')];image=None
                if row['reason']not in ('annotation_frame_outside_video','missing_released_crop_box'):
                    if row['clip']!=clip:
                        if cap is not None:cap.release()
                        clip=row['clip'];cap=cv2.VideoCapture('scratch/guifir_model_20261109/train_videos/'+clip+'.mp4')
                    index=int(Path(row['filename']).stem.rsplit('_',1)[1]);cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,bgr=cap.read()
                    if not ok:raise ValueError('Cannot reread training frame')
                    boxes=np.asarray(boxes,float);lo=boxes[:,:2].min(0);hi=boxes[:,2:].max(0);center=(lo+hi)/2;side=max(hi-lo)*1.1;size=min(512,max(128,int(np.ceil(side))));matrix=np.array([[size/side,0,size/2-center[0]*size/side],[0,size/side,size/2-center[1]*size/side]],np.float32)
                    image=cv2.warpAffine(bgr[...,::-1],matrix,(size,size),borderValue=(124,116,104))
                view=image
            else:
                view,_=affine_view(image,rng.uniform(-12,12),rng.uniform(.9,1),rng.uniform(-.5,.5,2));view=np.clip(view.astype(float)*rng.uniform(.85,1.15),0,255).astype(np.uint8)
            if available[i]:
                _,ok,details=board_relationships(view,dummy)
                if not ok:raise ValueError('Replayed geometric profile disagrees')
                # Replay must exactly match the original geometry before any feature correction.
                np.testing.assert_allclose(original[i,-6:-4],details['axis'],atol=1e-5)
                np.testing.assert_allclose(original[i,-4],details['width']/max(view.shape[:2]),atol=1e-5)
                values[i],applied=refined_features(view,original[i],details);count['refined'if applied else'fallback']+=1
            else:count['unavailable']+=1
            if i%1500==0:print(json.dumps({'views':i,'of':len(rows),'seconds':time.perf_counter()-start,**count}),flush=True)
    finally:
        if cap is not None:cap.release()
    out.mkdir(parents=True);arrays['features']=values;np.savez_compressed(out/'features.npz',**arrays);(out/'manifest.json').write_bytes((source/'manifest.json').read_bytes())
    updated={**meta,'features_sha256':sha256(out/'features.npz'),'manifest_sha256':sha256(out/'manifest.json'),'refinement_code_sha256':sha256(__file__),'refinement_counts':dict(count),'refinement_seconds':time.perf_counter()-start,'original_features_sha256':meta['features_sha256'],'targets_masks_groups_unchanged':True,'limits':meta['limits']+' Uses actual detected fret intervals and estimated nut-side orientation; no independently verified absolute grid or contact.'}
    (out/'audit.json').write_text(json.dumps(updated,indent=2)+'\n');(RESULTS/'data_audit.json').write_text(json.dumps(public_audit(updated),indent=2)+'\n');print(json.dumps(dict(count)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','train']);a=p.parse_args()
    if a.command=='prepare':prepare()
    else:
        import guifir_relationships as experiment
        experiment.WORK=WORK;experiment.RESULTS=RESULTS;experiment.ARCHITECTURE=RefinedPredictor.ARCHITECTURE;experiment.train()
