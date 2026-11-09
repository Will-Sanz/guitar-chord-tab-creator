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
        if slope>0:q=len(relative)-1-q;result[-6:-4]*=-1
        xy[:,0]=q;refined=True
    result[62:104]=xy.ravel().clip(-12,30)
    cells=np.array([(f-.5,s)for s in range(6)for f in range(20)])
    d=((xy[[8,12,16,20],None]-cells[None])/[.6,.7])**2
    occupancy=(np.exp(-d.sum(2)/2)*result[104:125][[8,12,16,20],None]).max(0).reshape(6,20)
    occupancy[:,0]=0 # An open string has no finger-pad contact cell.
    result[155:275]=occupancy.ravel();result[-1]=float(refined)
    assert np.isfinite(result).all()
    return result,refined


class RefinedEncoder(GeometryEncoder):
    def encode(self,rgb):
        values,ok,details=super().encode(rgb)
        if ok:values,applied=refine(values,details);details['actual_interval_refinement']=applied
        return values,ok,details


class RefinedPredictor(RelationshipPredictor):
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
                values[i],applied=refine(original[i],details);count['refined'if applied else'fallback']+=1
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
        experiment.WORK=WORK;experiment.RESULTS=RESULTS;experiment.train()
