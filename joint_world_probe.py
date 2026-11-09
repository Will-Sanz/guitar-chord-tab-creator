"""Training-only availability test for RTMPose-aligned pretrained3D hand output."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
from guifir_pose import JointEstimator
from joint_graph_experiment import assets_check,DATA
from supervised_model import sha256
from ta_chords_experiment import load_inputs

ROOT=Path('results/joint_world_probe_2026_11_09')
WORK=Path('scratch/joint_world_probe_20261109')
MODEL=Path('models/hand_landmarker.task')
MODEL_SHA='fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'


def world_features(points):
    p=np.asarray(points,float)
    if p.shape!=(21,3)or not np.isfinite(p).all():raise ValueError('Expected21 finite world joints')
    p=p-p[0];scale=np.linalg.norm(p[9])
    if scale<1e-6:raise ValueError('Degenerate3D palm')
    p/=scale;ii,jj=np.triu_indices(21,1);d=np.linalg.norm(p[ii]-p[jj],axis=1);bends=[]
    for start in (1,5,9,13,17):
        for j in (start+1,start+2):
            u,v=p[j-1]-p[j],p[j+1]-p[j];bends.append(np.dot(u,v)/max(np.linalg.norm(u)*np.linalg.norm(v),1e-6))
    return np.r_[d,bends].clip(-16,16).astype(np.float32)


def align_hand(rgb,points):
    p=np.asarray(points,float)[:,:2]
    if p.shape!=(21,2)or not np.isfinite(p).all()or rgb.dtype!=np.uint8:raise ValueError('Invalid hand crop inputs')
    v=p[9]-p[0];length=np.linalg.norm(v)
    if length<1e-3:raise ValueError('Degenerate projected palm')
    v/=length;u=np.array([-v[1],v[0]]);basis=np.array([u,-v]);projected=p@basis.T;lo,hi=projected.min(0),projected.max(0);side=max(32.,float((hi-lo).max())*1.5);center=(lo+hi)/2
    matrix=np.c_[448/side*basis,np.array([224.,224.])-448/side*center]
    return cv2.warpAffine(rgb,matrix,(448,448),borderValue=(124,116,104)),matrix


class WorldEstimator:
    def __init__(self):
        import mediapipe as mp
        assets_check()
        if sha256(MODEL)!=MODEL_SHA:raise ValueError('Official hand task changed')
        self.rtm=JointEstimator();self.detector=mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),running_mode=mp.tasks.vision.RunningMode.IMAGE,num_hands=1))
    def world(self,image):
        import mediapipe as mp
        result=self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(image)))
        if not result.hand_world_landmarks:return None,'no_world_hand'
        points=np.array([[p.x,p.y,p.z]for p in result.hand_world_landmarks[0]],np.float32)
        try:world_features(points)
        except ValueError:return None,'degenerate_world_joints'
        return points,'usable'
    def close(self):self.detector.close()


def select(rows):
    groups=defaultdict(dict)
    for i,r in enumerate(rows):
        if r['view']==0 and r['corpus']=='tutorial':groups[r['chord'],r['instructor_id']].setdefault(r['hold_id'],i)
    people=sorted({person for _,person in groups});assert len(people)==4;ids=[]
    for chord in ('C','G','D'):
        queues={person:list(sorted(groups[chord,person].items()))for person in people};selected=[]
        while len(selected)<10:
            added=False
            for person in people:
                if queues[person]and len(selected)<10:selected.append(queues[person].pop(0)[1]);added=True
            if not added:raise ValueError('Insufficient independent training holds')
        ids.extend(selected)
    assert len(ids)==30 and len({rows[i]['hold_id']for i in ids})==30;return ids


def main():
    if (ROOT/'coverage.json').exists():raise FileExistsError('Preserve first world availability probe')
    cv2.setNumThreads(2);rows,images,audit=load_inputs(DATA,'train');ids=select(rows);estimator=WorldEstimator();ledger=[];start=time.perf_counter()
    try:
        for i in ids:
            r=rows[i];image=images[i];native,native_reason=estimator.world(image);p=estimator.rtm.predict(image)
            if p is None:aligned=None;reason='no_rtm_hand'
            else:field,_=align_hand(image,p);aligned,reason=estimator.world(field)
            ledger.append({'frame_id':r['frame_id'],'hold_id':r['hold_id'],'source':r['instructor_id'],'chord':r['chord'],'rtm_available':p is not None,'native_world':None if native is None else native.tolist(),'aligned_world':None if aligned is None else aligned.tolist(),'native_reason':native_reason,'aligned_reason':reason})
    finally:estimator.close()
    WORK.mkdir(parents=True,exist_ok=True);(WORK/'predictions.json').write_text(json.dumps(ledger,indent=2)+'\n');result={'training_only':True,'native_fields':30,'independent_selected_holds':30,'training_sources':4,'by_class':{c:{'total':10,'rtm_available':sum(r['rtm_available']for r in ledger if r['chord']==c),'native_world_available':sum(r['native_world']is not None for r in ledger if r['chord']==c),'aligned_world_available':sum(r['aligned_world']is not None for r in ledger if r['chord']==c)}for c in ('C','G','D')},'sources_with_aligned_output':len({r['source']for r in ledger if r['aligned_world']is not None}),'native_reasons':dict(Counter(r['native_reason']for r in ledger)),'aligned_reasons':dict(Counter(r['aligned_reason']for r in ledger)),'task_sha256':sha256(MODEL),'code_sha256':sha256(__file__),'source_input_sha256':audit['inputs_sha256'],'private_ledger_sha256':sha256(WORK/'predictions.json'),'seconds':time.perf_counter()-start,'joint_accuracy_verified':False,'classifier_trained':False,'new143_scores_opened':False,'limits':'Availability of model estimates, not verified hand presence,3D metric correctness or finger/string/fret contacts. Training30 holds are correlated within four original sources.'}
    result['coverage_gate_passed']=all(v['aligned_world_available']>=6 for v in result['by_class'].values())and result['sources_with_aligned_output']>=3
    (ROOT/'coverage.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
