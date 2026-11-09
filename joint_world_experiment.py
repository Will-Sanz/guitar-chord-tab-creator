"""Gated world-only and hybrid2D/3D finger-relationship experiment adapter."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import shutil
import numpy as np
import joint_graph_experiment as base
from joint_world_direct_probe import DirectLandmarks
from joint_world_probe import align_hand,world_features
from guifir_pose import JointEstimator
from supervised_model import sha256

FAMILY='hybrid'
ROOT=Path('results/joint_hybrid_2026_11_09')
WORK=Path('scratch/joint_hybrid_20261109')


def combine(p,world,presence):
    if p is None:return np.zeros(441,np.float32),False
    xy=base.graph_features(p);w=np.zeros(220,np.float32);ok=False
    if presence>=.5:
        try:w=world_features(world);ok=True
        except ValueError:pass
    return np.r_[xy,w,float(ok)].astype(np.float32),True


class Encoder:
    def __init__(self):self.rtm=JointEstimator();self.net=DirectLandmarks()
    def features(self,rgb):
        p=self.rtm.predict(rgb)
        if p is None:x,ok=combine(None,None,0)
        else:
            crop,_=align_hand(rgb,p);_,presence,_,world=self.net.predict(crop);x,ok=combine(p,world,presence)
        return (x,ok)if FAMILY=='hybrid'else(x[220:440],bool(ok and x[-1]))


def descriptor():return 'rtm2D220_world3D220_presence1_v1'if FAMILY=='hybrid'else'world3D220_presence_gated_v1'


def load_state(path):
    with np.load(path,allow_pickle=False)as z:s={k:z[k]for k in z.files}
    if str(s.pop('descriptor',None))!=descriptor():raise ValueError('Wrong world/hybrid descriptor')
    kind=str(s['kind']);classes=4 if kind=='rbf4'else 3
    if kind not in base.VARIANTS or any(not np.isfinite(v).all()for k,v in s.items()if k!='kind')or s['mean'].shape!=(base.SIZE,)or s['std'].shape!=(base.SIZE,)or np.any(s['std']<=0)or int(s['classes'])!=classes:raise ValueError('Invalid world graph state')
    if kind=='linear3':expected=(base.SIZE+1,classes)
    else:
        if s['centers'].ndim!=2 or s['centers'].shape[1]!=base.SIZE or float(s['gamma'])<=0:raise ValueError('Invalid world kernel')
        expected=(len(s['centers']),classes)
    if s['coef'].shape!=expected:raise ValueError('Invalid world coefficients')
    return s


def configure(family):
    global FAMILY,ROOT,WORK
    if family not in ('world','hybrid'):raise ValueError('Unknown family')
    FAMILY=family;ROOT=Path(f'results/joint_{family}_2026_11_09');WORK=Path(f'scratch/joint_{family}_20261109');base.ROOT=ROOT;base.WORK=WORK;base.SIZE=441 if family=='hybrid'else 220;base.Encoder=Encoder;base.load_state=load_state


def prepare():
    if FAMILY=='hybrid':
        base.prepare();source=Path('scratch/joint_graph_20261109');old=json.loads(Path('results/joint_graph_2026_11_09/data_audit.json').read_text())
        assert sha256(WORK/'rows.json')==old['private_rows_sha256']
        with np.load(source/'features.npz',allow_pickle=False)as a,np.load(WORK/'features.npz',allow_pickle=False)as b:
            for key in ('validation_rgb','validation_truth','train_available','validation_available'):np.testing.assert_array_equal(a[key],b[key])
            for key in ('train','validation'):np.testing.assert_array_equal(a[key],b[key][:,:220])
    else:
        source=Path('scratch/joint_hybrid_20261109');parent=json.loads(Path('results/joint_hybrid_2026_11_09/data_audit.json').read_text())
        if (WORK/'features.npz').exists():raise FileExistsError('Preserve world cache')
        if sha256(source/'features.npz')!=parent['feature_cache_sha256']or sha256(source/'rows.json')!=parent['private_rows_sha256']:raise ValueError('Hybrid cache changed')
        with np.load(source/'features.npz',allow_pickle=False)as z:arrays={k:z[k].copy()for k in z.files}
        for split in ('train','validation'):
            arrays[split+'_available']&=arrays[split][:,-1].astype(bool);arrays[split]=arrays[split][:,220:440]
        WORK.mkdir(parents=True,exist_ok=True);np.savez_compressed(WORK/'features.npz',**arrays);shutil.copyfile(source/'rows.json',WORK/'rows.json');base.save(ROOT/'data_audit.json',{**parent,'parent_feature_sha256':parent['feature_cache_sha256'],'feature_cache_sha256':sha256(WORK/'features.npz'),'feature_size':220})
    audit=json.loads((ROOT/'data_audit.json').read_text());rows=json.loads((WORK/'rows.json').read_text())['train']
    with np.load(WORK/'features.npz',allow_pickle=False)as z:
        train=z['train_available'];valid=z['validation_available'];world=z['train'][:,-1].astype(bool)if FAMILY=='hybrid'else train
        audit.update(descriptor=descriptor(),descriptor_code_sha256=sha256(__file__),reused_algorithm_sha256=sha256(base.__file__),usable_training_fields=int(train.sum()),usable_validation_fields=int(valid.sum()),usable_class_counts=dict(Counter(r['chord']for r,ok in zip(rows,train)if ok)),gated_world_training_counts=dict(Counter(r['chord']for r,ok in zip(rows,world)if ok)),gated_world_validation_fields=int(z['validation'][:,-1].sum())if FAMILY=='hybrid'else int(valid.sum()),native_rows_and_RGB_controls_verified_unchanged=True)
    base.save(ROOT/'data_audit.json',audit)


def fit():
    base.fit();unwrapped=WORK/'unwrapped_fit';unwrapped.mkdir();shutil.copyfile(ROOT/'selection.json',unwrapped/'selection.json');selection=json.loads((ROOT/'selection.json').read_text())
    for kind in base.VARIANTS:
        p=ROOT/(kind+'.npz')
        with np.load(p,allow_pickle=False)as z:state={k:z[k]for k in z.files}
        p.rename(unwrapped/p.name);np.savez_compressed(p,**state,descriptor=np.array(descriptor()));loaded=load_state(p)
        for key in state:np.testing.assert_array_equal(loaded[key],state[key])
        selection['variants'][kind].update(unwrapped_sha256=sha256(unwrapped/p.name),model_sha256=sha256(p))
    selection.update(primary='rbf3'if FAMILY=='hybrid'else'world_rbf3_control',descriptor=descriptor(),descriptor_code_sha256=sha256(__file__),numerical_arrays_unchanged_by_metadata=True);base.save(ROOT/'selection.json',selection)


def benchmark():
    path=Path('results/joint_graph_2026_11_09/benchmark_variants.py');spec=importlib.util.spec_from_file_location('world_benchmark',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.main()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('family',choices=['world','hybrid']);p.add_argument('command',choices=['prepare','fit','score','benchmark']);a=p.parse_args();configure(a.family);ROOT.mkdir(exist_ok=True)
    if a.command=='prepare':prepare()
    elif a.command=='fit':fit()
    elif a.command=='benchmark':benchmark()
    else:
        base.score();result=json.loads((ROOT/'reused_results.json').read_text());result.update(inherited_score_function_default_primary='rbf4',primary='rbf3'if FAMILY=='hybrid'else'world_rbf3_control',descriptor=descriptor());base.save(ROOT/'reused_results.json',result)
