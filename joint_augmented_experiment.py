"""Fixed mild projected-view augmentation of the frozen hybrid finger graph."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import joint_world_experiment as world
import joint_graph_experiment as base
from supervised_model import sha256

ROOT=Path('results/joint_augmented_2026_11_09')
WORK=Path('scratch/joint_augmented_20261109')
SOURCE=Path('scratch/joint_hybrid_20261109')
DESCRIPTOR='hybrid441_mild_projected_training_views_v1'


def augmented_views(feature):
    x=np.asarray(feature,float)
    if x.shape!=(441,)or not np.isfinite(x).all():raise ValueError('Expected finite hybrid graph')
    ii,jj=np.triu_indices(21,1);d=np.zeros((21,21));d[ii,jj]=x[:210];d[jj,ii]=x[:210]
    if np.any(d<0):raise ValueError('Negative distance')
    j=np.eye(21)-np.ones((21,21))/21;g=-.5*j@(d*d)@j;values,vectors=np.linalg.eigh((g+g.T)/2)
    if values[-2]<1e-8:return [],'rank_deficient'
    p=vectors[:,-2:]*np.sqrt(np.maximum(values[-2:],0));recovered=np.linalg.norm(p[:,None]-p[None],axis=2)
    if np.linalg.norm(recovered-d)/max(np.linalg.norm(d),1e-8)>.001:return [],'inconsistent_clipped_distances'
    out=[]
    for matrix in (np.array([[.85,.15],[0,1]]),np.array([[1,0],[-.15,.85]])):
        row=x.copy();row[:220]=base.graph_features(p@matrix.T);out.append(row.astype(np.float32))
    return out,'usable'


def configure():
    world.configure('hybrid');world.ROOT=ROOT;world.WORK=WORK;world.descriptor=lambda:DESCRIPTOR;base.ROOT=ROOT;base.WORK=WORK


def prepare():
    if (WORK/'features.npz').exists():raise FileExistsError('Preserve first augmented cache')
    parent=json.loads(Path('results/joint_hybrid_2026_11_09/data_audit.json').read_text())
    if sha256(SOURCE/'features.npz')!=parent['feature_cache_sha256']or sha256(SOURCE/'rows.json')!=parent['private_rows_sha256']:raise ValueError('Frozen hybrid cache changed')
    with np.load(SOURCE/'features.npz',allow_pickle=False)as z:a={k:z[k].copy()for k in z.files}
    record=json.loads((SOURCE/'rows.json').read_text());rows=list(record['train']);features=list(a['train']);ok=list(a['train_available']);reasons=Counter()
    for i,r in enumerate(record['train']):
        if r['corpus']=='tutorial':reasons['tutorial_unchanged']+=1;continue
        if not a['train_available'][i]:reasons['source_unavailable']+=1;continue
        views,reason=augmented_views(a['train'][i]);reasons[reason]+=1
        for v,x in enumerate(views,1):features.append(x);ok.append(True);rows.append({**r,'frame_id':r['frame_id']+f':geometry_view{v}'})
    assert sum(r['corpus']=='tutorial'for r in rows)==102
    a['train']=np.stack(features);a['train_available']=np.array(ok,bool);WORK.mkdir(parents=True,exist_ok=True);np.savez_compressed(WORK/'features.npz',**a);record['train']=rows;base.save(WORK/'rows.json',record)
    audit={**parent,'native_training_fields':1526,'derived_training_observations':len(rows),'additional_geometry_views':len(rows)-1526,'augmentation_reasons':dict(reasons),'parent_feature_sha256':parent['feature_cache_sha256'],'feature_cache_sha256':sha256(WORK/'features.npz'),'private_rows_sha256':sha256(WORK/'rows.json'),'usable_training_observations':int(a['train_available'].sum()),'observation_class_counts':dict(Counter(r['chord']for r in rows)),'descriptor':DESCRIPTOR,'descriptor_code_sha256':sha256(__file__),'augmentation_limits':'Approximate2D view perturbations, not new photos or exact3D projections. Tutorial rows and all validation observations unchanged.'};base.save(ROOT/'data_audit.json',audit);print(json.dumps(audit),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','fit','score','benchmark']);a=p.parse_args();configure()
    if a.command=='prepare':prepare()
    elif a.command=='fit':
        world.fit();s=json.loads((ROOT/'selection.json').read_text());s['descriptor_code_sha256']=sha256(__file__);s['reused_world_adapter_sha256']=sha256(world.__file__);base.save(ROOT/'selection.json',s)
    elif a.command=='benchmark':world.benchmark()
    else:
        base.score();r=json.loads((ROOT/'reused_results.json').read_text());r.update(primary='rbf3',inherited_score_function_default_primary='rbf4',descriptor=DESCRIPTOR);base.save(ROOT/'reused_results.json',r)
