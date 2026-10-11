"""Development iteration after the measured landmark-detection failure.

The official test split has already been inspected during development: all results
are exploratory, not a new blind estimate of generalization to unseen recordings.
"""
import csv
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
from core import CHORDS, appearance_features, knn, metrics
from experiment import remove_overlap

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'data/image_manifest.json')
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    parser.add_argument('--model',type=Path,default=ROOT/'models/appearance.npz')
    args=parser.parse_args()
    args.results.mkdir(parents=True,exist_ok=True)
    args.model.parent.mkdir(parents=True,exist_ok=True)
    rows,removed=remove_overlap(json.loads(args.manifest.read_text()))
    start=time.perf_counter()
    values=[appearance_features(cv2.imread(str(ROOT/r['path'])))[:2] for r in rows]
    gray=np.stack([f[0] for f in values]);edge=np.stack([f[1] for f in values])
    ids={s:[i for i,r in enumerate(rows) if r['split']==s] for s in ('train','valid','test')}
    y=np.array([r['chord'] for r in rows])
    for split in ids:
        if set(y[ids[split]].tolist())!=set(CHORDS):
            raise ValueError(f'{split} must include every chord: {CHORDS}')
    def predict(split,weight):
        x=np.c_[gray,edge*weight]
        return [knn(x[ids['train']],y[ids['train']],x[i],3)[0] for i in ids[split]]
    val=[{'edge_weight':w,**metrics(y[ids['valid']],predict('valid',w))} for w in (.25,.5,1.0,2.0)]
    chosen=max(val,key=lambda r:r['macro_f1'])['edge_weight']
    pred=predict('test',chosen)
    gray_pred=predict('test',0.0)
    result={'protocol':__doc__,'validation':val,'edge_weight':chosen,'k':3,
            'test_intensity_only':metrics(y[ids['test']],gray_pred),
            'test_appearance':metrics(y[ids['test']],pred),'removed_overlap':removed,
            'elapsed_seconds':time.perf_counter()-start,
            'counts':{s:len(v) for s,v in ids.items()}}
    result['manifest']=str(args.manifest)
    (args.results/'appearance_metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    with (args.results/'appearance_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['path','truth','intensity_only','appearance'])
        for i,a,b in zip(ids['test'],gray_pred,pred):w.writerow([rows[i]['path'],y[i],a,b])
    x=np.c_[gray,edge*chosen]
    np.savez_compressed(args.model,x=x[ids['train']],y=y[ids['train']],edge_weight=chosen,k=3)
    print(json.dumps({k:result[k] for k in ['edge_weight','test_intensity_only','test_appearance']},indent=2))

if __name__=='__main__':main()
