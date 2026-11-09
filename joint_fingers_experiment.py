"""Controlled working-finger subsets of frozen2D/3D hand relationships."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import joint_world_experiment as world
import joint_graph_experiment as base
from supervised_model import sha256

FAMILY='four'
ROOT=Path('results/joint_fingers_four_2026_11_09')
WORK=Path('scratch/joint_fingers_four_20261109')
SOURCE=Path('scratch/joint_hybrid_20261109')
OriginalEncoder=world.Encoder


def columns(family):
    if family not in ('three','four'):raise ValueError('Unknown working-finger subset')
    nodes=[0,*range(5,17 if family=='three'else 21)];ii,jj=np.triu_indices(21,1);dist=np.flatnonzero(np.isin(ii,nodes)&np.isin(jj,nodes));bend=np.arange(212,218 if family=='three'else 220);one=np.r_[dist,bend]
    return np.r_[one,220+one,440]


class Encoder:
    def __init__(self):self.original=OriginalEncoder()
    def features(self,rgb):
        x,ok=self.original.features(rgb);return x[columns(FAMILY)],ok


def configure(family):
    global FAMILY,ROOT,WORK
    FAMILY=family;ROOT=Path(f'results/joint_fingers_{family}_2026_11_09');WORK=Path(f'scratch/joint_fingers_{family}_20261109');world.configure('hybrid');world.ROOT=ROOT;world.WORK=WORK;world.descriptor=lambda:f'hybrid_working_fingers_{family}_v1';base.ROOT=ROOT;base.WORK=WORK;base.SIZE=len(columns(family));base.Encoder=Encoder


def prepare():
    if (WORK/'features.npz').exists():raise FileExistsError('Preserve working-finger cache')
    parent=json.loads(Path('results/joint_hybrid_2026_11_09/data_audit.json').read_text())
    if sha256(SOURCE/'features.npz')!=parent['feature_cache_sha256']or sha256(SOURCE/'rows.json')!=parent['private_rows_sha256']:raise ValueError('Frozen hybrid cache changed')
    with np.load(SOURCE/'features.npz',allow_pickle=False)as z:a={k:z[k].copy()for k in z.files}
    for split in ('train','validation'):a[split]=a[split][:,columns(FAMILY)]
    WORK.mkdir(parents=True,exist_ok=True);np.savez_compressed(WORK/'features.npz',**a);shutil.copyfile(SOURCE/'rows.json',WORK/'rows.json');assert sha256(WORK/'rows.json')==parent['private_rows_sha256']
    base.save(ROOT/'data_audit.json',{**parent,'parent_feature_sha256':parent['feature_cache_sha256'],'feature_cache_sha256':sha256(WORK/'features.npz'),'descriptor':world.descriptor(),'descriptor_code_sha256':sha256(__file__),'feature_size':base.SIZE,'selected_parent_columns':columns(FAMILY).tolist(),'targets_masks_groups_RGB_controls_unchanged':True})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('family',choices=['three','four']);p.add_argument('command',choices=['prepare','fit','score','benchmark']);a=p.parse_args();configure(a.family);ROOT.mkdir(exist_ok=True)
    if a.command=='prepare':prepare()
    elif a.command=='fit':
        world.fit();s=json.loads((ROOT/'selection.json').read_text());s['descriptor_code_sha256']=sha256(__file__);s['reused_world_adapter_sha256']=sha256(world.__file__);base.save(ROOT/'selection.json',s)
    elif a.command=='benchmark':world.benchmark()
    else:
        base.score();r=json.loads((ROOT/'reused_results.json').read_text());r.update(primary='rbf3',overall_primary='four_rbf3',inherited_score_function_default_primary='rbf4',descriptor=world.descriptor());base.save(ROOT/'reused_results.json',r)
