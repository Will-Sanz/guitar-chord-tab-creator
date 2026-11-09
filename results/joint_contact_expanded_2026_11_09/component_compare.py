"""Compare frozen checkpoints on identical monitoring crops, without chord-score tuning."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from joint_contact_model import Predictor,load_data
from supervised_model import sha256

ROOT=Path(__file__).resolve().parent


def main():
    if (ROOT/'component_comparison.json').exists():raise FileExistsError('Retain the first component comparison')
    frozen=json.loads((ROOT/'evaluation_freeze.json').read_text())
    assert all(sha256(p)==digest for p,digest in frozen['files'].items())
    images,points,valid,contact,known,rows,provenance=load_data([
        'scratch/joint_contact_20261109/expanded/session_02',
        'scratch/joint_contact_20261109/guitar_prepared'])
    ids=np.array([i for i,r in enumerate(rows)if r['split']=='valid'])
    images,points,valid,contact,known=[x[ids]for x in (images,points,valid,contact,known)]
    rows=[rows[i]for i in ids];torch.set_num_threads(2)
    device='mps'if torch.backends.mps.is_available()else'cpu'
    results={}
    for name,path in [('pilot',ROOT.parent/'joint_contact_2026_11_09/pose.pt'),('expanded',ROOT/'pose.pt')]:
        model=Predictor(path).model.to(device).eval();positions=[];presses=[]
        with torch.inference_mode():
            for s in range(0,len(rows),16):
                x=torch.from_numpy(images[s:s+16].transpose(0,3,1,2).copy()).float().to(device)/255
                a,b=model(x);peaks=a.flatten(2).argmax(2).cpu().numpy()
                positions.extend(np.stack((peaks%128,peaks//128),-1));presses.extend(b.sigmoid().cpu().numpy()>=.5)
        error=np.linalg.norm(np.array(positions)-points,axis=2);pred=np.array(presses);truth=contact.astype(bool);groups={}
        for source in sorted({r['source']for r in rows}):
            keep=np.array([r['source']==source for r in rows]);mask=known&keep[:,None]
            tp=int((pred&truth&mask).sum());fp=int((pred&~truth&mask).sum());fn=int((~pred&truth&mask).sum())
            assert tp+fn==int((truth&mask).sum())and tp+fp==int((pred&mask).sum())
            d=error[valid&keep[:,None]]
            groups[source]={'crops':int(keep.sum()),'joint_references':len(d),'joint_error_px':float(d.mean())if len(d)else None,
                            'joint_hits_5px':int((d<=5).sum()),'contact_known':int(mask.sum()),'contact_tp_fp_fn':[tp,fp,fn],
                            'contact_precision':tp/max(tp+fp,1),'contact_recall':tp/max(tp+fn,1),'contact_f1':2*tp/max(2*tp+fp+fn,1)}
        results[name]={'checkpoint_sha256':sha256(path),'sources':groups}
    result={'results':results,'provenance':provenance,'device':device,'contact_threshold':.5,
            'limits':'Matched monitoring crops, not blind people. Contact4D fields use reference-derived crops; guitar fields use successful assisted detections. No guitar joint pixels or exact contact locations. No threshold or checkpoint selected using this comparison.'}
    (ROOT/'component_comparison.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(results))


if __name__=='__main__':main()
