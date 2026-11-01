"""Reproduce the image pilot: baseline, validation-selected edge iteration, test."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
import vision
from core import CHORDS, UNKNOWN, knn, metrics
from vision import make_detector, features

ROOT=Path(__file__).resolve().parent


def source_id(path):
    # Keep Roboflow augmentations of one named source image in the same split.
    name=Path(path).name
    return name.split('.rf.')[0] if '.rf.' in name else name


def remove_overlap(rows):
    """Test has priority; exclude exact pixels / source filenames in other splits."""
    seen_hash,seen_source={},{}
    kept=[];removed=[]
    for split in ('test','valid','train'):
        for row in rows:
            if row['split'] != split:continue
            image=cv2.imread(str(ROOT/row['path']))
            if image is None:raise ValueError(f'Cannot read {row["path"]}')
            digest=hashlib.sha256(image.shape.__repr__().encode()+image.tobytes()).hexdigest()
            source=source_id(row['path'])
            if digest in seen_hash or (source in seen_source and seen_source[source] != split):
                removed.append(row['path']);continue
            seen_hash[digest]=split;seen_source[source]=split;kept.append(row)
    return kept,removed


def cache_key(rows):
    def digest(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream,'sha256').hexdigest()
    identity={
        'rows':rows,
        'images':[digest(ROOT/row['path']) for row in rows],
        'hand_model':digest(vision.MODEL),
        'feature_code':{name:digest(ROOT/name) for name in ('core.py','vision.py')},
    }
    return hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()


def score(rows,landmarks,edges,train_ids,eval_ids,weight):
    train=np.concatenate([landmarks[train_ids],edges[train_ids]*weight],axis=1)
    labels=np.array([rows[i]['chord'] for i in train_ids])
    predictions=[]
    for i in eval_ids:
        if not np.isfinite(landmarks[i]).all():predictions.append(UNKNOWN);continue
        q=np.concatenate([landmarks[i],edges[i]*weight])
        predictions.append(knn(train,labels,q)[0])
    return metrics([rows[i]['chord'] for i in eval_ids],predictions),predictions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh',action='store_true')
    args=parser.parse_args()
    rows=json.loads((ROOT/'data/image_manifest.json').read_text())
    rows,removed=remove_overlap(rows)
    cache=ROOT/'results/image_features.npz'
    key=cache_key(rows)
    started=time.perf_counter()
    if cache.exists() and not args.refresh:
        with np.load(cache,allow_pickle=False) as z:
            if str(z['key']) != key:
                raise ValueError('Image data, hand model, or feature code changed, or cache is from an older version; run with --refresh')
            land,edge=z['landmarks'],z['edges']; extract_seconds=float(z['seconds'])
    else:
        land=np.full((len(rows),63),np.nan,dtype=np.float32)
        edge=np.full((len(rows),64),np.nan,dtype=np.float32)
        with make_detector() as detector:
            for i,row in enumerate(rows):
                value=features(cv2.imread(str(ROOT/row['path'])),detector)
                if value is not None:land[i],edge[i]=value[:2]
                if i%50==0:print(f'Extracted {i}/{len(rows)}',flush=True)
        extract_seconds=time.perf_counter()-started
        np.savez_compressed(cache,key=key,landmarks=land,edges=edge,seconds=extract_seconds)
    ids={split:[i for i,r in enumerate(rows) if r['split']==split] for split in ('train','valid','test')}
    training=[i for i in ids['train'] if np.isfinite(land[i]).all()]
    if set(rows[i]['chord'] for i in training)!=set(CHORDS):
        raise ValueError('Need detectable training examples for every chord')
    val=[]
    for weight in (0.0,0.25,0.5,1.0):
        m,_=score(rows,land,edge,training,ids['valid'],weight)
        val.append({'edge_weight':weight,**m})
    # Only validation selects hyperparameters. Test is evaluated after selection.
    chosen=max(val[1:],key=lambda m:m['macro_f1'])['edge_weight']
    baseline,raw=score(rows,land,edge,training,ids['test'],0.0)
    iteration,improved=score(rows,land,edge,training,ids['test'],chosen)
    deployment=max(val,key=lambda m:m['macro_f1'])['edge_weight']
    model_x=np.concatenate([land[training],edge[training]*deployment],axis=1)
    model_y=np.array([rows[i]['chord'] for i in training])
    np.savez_compressed(ROOT/'models/chords.npz',x=model_x,y=model_y,edge_weight=deployment,k=3)
    result={
        'protocol':'Exploratory official image splits; not player/take-disjoint. No video chord accuracy claim.',
        'dataset_revision':'4781653699f22293e7ee6109871565595737b1a5',
        'removed_overlap':removed,'k':3,'iteration_edge_weight':chosen,'deployment_edge_weight':deployment,
        'validation':val,'test_baseline':baseline,'test_iteration':iteration,
        'splits':{s:{'images':len(ii),'detected':sum(bool(np.isfinite(land[i]).all()) for i in ii),
                     'classes':{c:sum(rows[i]['chord']==c for i in ii) for c in CHORDS}} for s,ii in ids.items()},
        'extraction_seconds':extract_seconds,'opencv_version':cv2.__version__, 'numpy_version':np.__version__}
    (ROOT/'results/metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    with (ROOT/'results/test_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['path','truth','detected','baseline','iteration'])
        for i,a,b in zip(ids['test'],raw,improved):
            w.writerow([rows[i]['path'],rows[i]['chord'],bool(np.isfinite(land[i]).all()),a,b])
    print(json.dumps({k:result[k] for k in ['splits','test_baseline','test_iteration','deployment_edge_weight']},indent=2))

if __name__=='__main__':main()
