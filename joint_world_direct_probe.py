"""Training-only direct TFLite landmark-network availability diagnostic."""
from collections import Counter
import json
from pathlib import Path
import time
import cv2
import numpy as np
from joint_world_probe import MODEL,MODEL_SHA,align_hand,world_features,select
from joint_graph_experiment import assets_check,DATA,save
from guifir_pose import JointEstimator
from supervised_model import sha256
from ta_chords_experiment import load_inputs

ROOT=Path('results/joint_world_direct_2026_11_09')
WORK=Path('scratch/joint_world_direct_20261109')
NETWORK=WORK/'hand_landmarks_detector.tflite'
NETWORK_SHA='6acda74af3fbf40e68265c20c7394b2bad81a16a481dcd79ad7a081887c3d6b9'


def network_input(rgb):
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:raise ValueError('Expected RGB uint8 image')
    return np.ascontiguousarray(cv2.resize(rgb,(224,224),interpolation=cv2.INTER_LINEAR)[None].astype(np.float32)/255.)


def decode(outputs):
    if len(outputs)!=4 or [np.asarray(v).shape for v in outputs]!=[(1,63),(1,1),(1,1),(1,63)]:raise ValueError('Unexpected landmark output schema')
    if not all(np.isfinite(v).all()for v in outputs):raise ValueError('Nonfinite network output')
    presence=float(outputs[1][0,0]);handedness=float(outputs[2][0,0])
    if not(0<=presence<=1 and 0<=handedness<=1):raise ValueError('Invalid probability range')
    return outputs[0].reshape(21,3),presence,handedness,outputs[3].reshape(21,3)


class DirectLandmarks:
    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter
        if sha256(MODEL)!=MODEL_SHA or sha256(NETWORK)!=NETWORK_SHA:raise ValueError('Official landmark asset changed')
        self.net=Interpreter(model_path=str(NETWORK),num_threads=2);self.net.allocate_tensors();self.input=self.net.get_input_details();self.output=self.net.get_output_details()
        if len(self.input)!=1 or self.input[0]['shape'].tolist()!=[1,224,224,3]or self.input[0]['dtype']!=np.float32:raise ValueError('Unexpected model input')
        if [o['name']for o in self.output]!=['Identity','Identity_1','Identity_2','Identity_3']:raise ValueError('Unexpected model output order')
    def predict(self,rgb):
        self.net.set_tensor(self.input[0]['index'],network_input(rgb));self.net.invoke()
        return decode([self.net.get_tensor(o['index'])for o in self.output])


def main():
    if (ROOT/'coverage.json').exists():raise FileExistsError('Preserve first direct-world probe')
    assets_check();cv2.setNumThreads(2);rows,images,audit=load_inputs(DATA,'train');ids=select(rows);rtm=JointEstimator();net=DirectLandmarks();ledger=[];start=time.perf_counter()
    prior=json.loads(Path('scratch/joint_world_probe_20261109/predictions.json').read_text());assert [rows[i]['frame_id']for i in ids]==[r['frame_id']for r in prior]
    for i in ids:
        r=rows[i];p=rtm.predict(images[i]);out={'frame_id':r['frame_id'],'hold_id':r['hold_id'],'source':r['instructor_id'],'chord':r['chord'],'rtm_available':p is not None,'finite_world':False,'presence_gated':False}
        if p is not None:
            crop,matrix=align_hand(images[i],p);xy,presence,handedness,world=net.predict(crop);out.update(presence=presence,handedness=handedness,image_joints=xy.tolist(),world_joints=world.tolist())
            try:world_features(world);out['finite_world']=True
            except ValueError:out['world_rejection']='degenerate_world_palm'
            out['presence_gated']=bool(out['finite_world']and presence>=.5)
            expected=np.c_[p[:,:2],np.ones(21)]@matrix.T/2;scale=np.linalg.norm(expected[9]-expected[0]);out['normalized_mean_2D_disagreement']=float(np.linalg.norm(xy[:,:2]-expected,axis=1).mean()/scale)
        ledger.append(out)
    save(WORK/'predictions.json',ledger);present=[r for r in ledger if r['rtm_available']];result={'training_only':True,'classifier_trained':False,'fields':30,'independent_holds':30,'source_groups':4,'same_fields_as_task_probe':True,'by_class':{c:{'total':10,**{key:sum(r[key]for r in ledger if r['chord']==c)for key in ('rtm_available','finite_world','presence_gated')},'median_presence':float(np.median([r['presence']for r in present if r['chord']==c]))}for c in ('C','G','D')},'gated_source_groups':len({r['source']for r in ledger if r['presence_gated']}),'presence_quantiles':np.quantile([r['presence']for r in present],[0,.25,.5,.75,1]).tolist(),'normalized_2D_disagreement_quantiles':np.quantile([r['normalized_mean_2D_disagreement']for r in present],[0,.25,.5,.75,1]).tolist(),'task_sha256':MODEL_SHA,'network_sha256':NETWORK_SHA,'code_sha256':sha256(__file__),'source_input_sha256':audit['inputs_sha256'],'private_ledger_sha256':sha256(WORK/'predictions.json'),'seconds':time.perf_counter()-start,'limits':'No joint ground truth, physical contact labels, chord classifier, validation/reused143/reserve scoring or warmed-up speed benchmark. Finite outputs and model agreement are not verified hand presence or accuracy.'}
    result['presence_gated_coverage_passed']=all(v['presence_gated']>=6 for v in result['by_class'].values())and result['gated_source_groups']>=3
    save(ROOT/'coverage.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
