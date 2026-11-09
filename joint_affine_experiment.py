"""Fixed palm-affine descriptor adapter for the frozen joint-graph experiment."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
import joint_graph_experiment as base
from supervised_model import sha256

ROOT=Path('results/joint_affine_2026_11_09')
WORK=Path('scratch/joint_affine_20261109')
SOURCE=Path('scratch/joint_graph_20261109')
DESCRIPTOR='palm_affine_pairwise210_bends10_v1'
OriginalEncoder=base.Encoder


def palm_features(points):
    p=np.asarray(points,float)
    if p.shape!=(21,2)or not np.isfinite(p).all():raise ValueError('Expected21 finite2D joints')
    # shortcut: a planar affine basis cannot recover hidden3D contacts; upgrade with verified guitar geometry.
    u,v=p[5]-p[17],p[9]-p[0];basis=np.c_[u,v];scale=np.linalg.norm(u)*np.linalg.norm(v)
    if scale<1e-8 or abs(np.linalg.det(basis))/scale<.05:return np.zeros(base.SIZE,np.float32),False,'degenerate_palm_basis'
    canonical=(p-p[0])@np.linalg.inv(basis).T
    return base.graph_features(canonical),True,'usable'


def canonical_graph(feature):
    x=np.asarray(feature,float)
    if x.shape!=(base.SIZE,)or not np.isfinite(x).all():raise ValueError('Invalid source graph')
    ii,jj=np.triu_indices(21,1);d=np.zeros((21,21));d[ii,jj]=x[:210];d[jj,ii]=x[:210]
    if np.any(d<0):raise ValueError('Negative joint distance')
    j=np.eye(21)-np.ones((21,21))/21;gram=-.5*j@(d*d)@j;values,vectors=np.linalg.eigh((gram+gram.T)/2)
    if values[-2]<1e-8:return np.zeros(base.SIZE,np.float32),False,'rank_deficient_joints'
    points=vectors[:,-2:]*np.sqrt(np.maximum(values[-2:],0));recovered=np.linalg.norm(points[:,None]-points[None],axis=2)
    stress=np.linalg.norm(recovered-d)/max(np.linalg.norm(d),1e-8)
    if stress>.001:return np.zeros(base.SIZE,np.float32),False,'inconsistent_clipped_distances'
    return palm_features(points)


class Encoder:
    def __init__(self):self.original=OriginalEncoder()
    def features(self,rgb):
        x,ok=self.original.features(rgb)
        if not ok:return x,False
        value,available,_=canonical_graph(x);return value,available


def load_state(path):
    with np.load(path,allow_pickle=False)as z:s={k:z[k]for k in z.files}
    if str(s.pop('descriptor',None))!=DESCRIPTOR:raise ValueError('Wrong joint descriptor model')
    kind=str(s['kind']);classes=4 if kind=='rbf4'else 3
    if kind not in base.VARIANTS or any(not np.isfinite(v).all()for k,v in s.items()if k!='kind')or s['mean'].shape!=(base.SIZE,)or s['std'].shape!=(base.SIZE,)or np.any(s['std']<=0)or int(s['classes'])!=classes:raise ValueError('Invalid affine graph state')
    if kind=='linear3':expected=(base.SIZE+1,classes)
    else:
        if s['centers'].ndim!=2 or s['centers'].shape[1]!=base.SIZE or float(s['gamma'])<=0:raise ValueError('Invalid affine kernel')
        expected=(len(s['centers']),classes)
    if s['coef'].shape!=expected:raise ValueError('Invalid affine coefficients')
    return s


def configure():
    # This adapter runs in its own CLI process; frozen source files and other runtimes are unchanged.
    base.ROOT=ROOT;base.WORK=WORK;base.Encoder=Encoder;base.load_state=load_state


def prepare():
    if (WORK/'features.npz').exists():raise FileExistsError('Preserve first affine cache')
    audit=json.loads(Path('results/joint_graph_2026_11_09/data_audit.json').read_text())
    if sha256(SOURCE/'features.npz')!=audit['feature_cache_sha256']or sha256(SOURCE/'rows.json')!=audit['private_rows_sha256']:raise ValueError('Frozen source graph cache changed')
    with np.load(SOURCE/'features.npz',allow_pickle=False)as z:arrays={k:z[k].copy()for k in z.files}
    counts={}
    for split in ('train','validation'):
        reasons=Counter();available=arrays[split+'_available']
        for i in range(len(available)):
            if not available[i]:reasons['source_unavailable']+=1;continue
            arrays[split][i],available[i],reason=canonical_graph(arrays[split][i]);reasons[reason]+=1
        counts[split]=dict(reasons)
    WORK.mkdir(parents=True,exist_ok=True);np.savez_compressed(WORK/'features.npz',**arrays);shutil.copyfile(SOURCE/'rows.json',WORK/'rows.json');rows=json.loads((WORK/'rows.json').read_text())['train']
    result={**audit,'source_graph_feature_sha256':audit['feature_cache_sha256'],'feature_cache_sha256':sha256(WORK/'features.npz'),'private_rows_sha256':sha256(WORK/'rows.json'),'descriptor':DESCRIPTOR,'descriptor_code_sha256':sha256(__file__),'reused_algorithm_sha256':sha256(base.__file__),'canonicalization':counts,'usable_training_fields':int(arrays['train_available'].sum()),'usable_validation_fields':int(arrays['validation_available'].sum()),'usable_class_counts':dict(Counter(r['chord']for r,ok in zip(rows,arrays['train_available'])if ok)),'targets_groups_native_inputs_unchanged':True,'limits':audit['limits']+' Palm-affine approximation is not3D pose recovery or physical contact mapping.'}
    base.save(ROOT/'data_audit.json',result);print(json.dumps(result),flush=True)


def fit():
    configure();base.fit();unwrapped=WORK/'unwrapped_fit';unwrapped.mkdir();shutil.copyfile(ROOT/'selection.json',unwrapped/'selection.json');selection=json.loads((ROOT/'selection.json').read_text())
    for kind in base.VARIANTS:
        p=ROOT/(kind+'.npz')
        with np.load(p,allow_pickle=False)as z:state={k:z[k]for k in z.files}
        p.rename(unwrapped/p.name);np.savez_compressed(p,**state,descriptor=np.array(DESCRIPTOR))
        loaded=load_state(p)
        for key in state:np.testing.assert_array_equal(loaded[key],state[key])
        selection['variants'][kind]['unwrapped_sha256']=sha256(unwrapped/p.name);selection['variants'][kind]['model_sha256']=sha256(p)
    selection.update(descriptor=DESCRIPTOR,descriptor_code_sha256=sha256(__file__),reused_algorithm_sha256=sha256(base.__file__),numerical_model_arrays_unchanged_by_serialization=True);base.save(ROOT/'selection.json',selection)


def benchmark():
    configure();path=Path('results/joint_graph_2026_11_09/benchmark_variants.py');spec=importlib.util.spec_from_file_location('affine_benchmark',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.main()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','fit','score','benchmark']);a=p.parse_args()
    if a.command=='prepare':prepare()
    elif a.command=='fit':fit()
    elif a.command=='benchmark':benchmark()
    else:configure();base.score()
