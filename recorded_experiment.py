"""Within-recording development test. Strum segments are NOT independent takes.

Strum 1 trains, strum 2 selects edge weight, strum 3 supplies a same-recording
holdout. Every chord has only one original recording, so this cannot estimate
accuracy on new recordings or rule out background shortcuts.
"""
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from core import CHORDS, appearance_features, knn, metrics
from predict import crop_roi, load_model

ROOT=Path(__file__).resolve().parent
CLIPS=ROOT/'data/recorded_strums/clips'
# One crop for every chord: no class-dependent localization or access to labels.
ROI=(.45,.20,.92,.85)
BACKGROUND_ROI=(0.,0.,.40,.55)

def samples(path,roi=ROI,step=.2):
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():raise ValueError(f'Cannot open {path}')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if fps<=0:cap.release();raise ValueError('Invalid FPS')
    duration=cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps
    try:
        targets=iter(np.arange(.2,duration-.15,step));target=next(targets,None);index=0
        while target is not None:
            ok,frame=cap.read()
            if not ok:raise ValueError(f'Cannot decode {path} at {target}')
            t=index/fps;index+=1
            if t+1e-6>=target:
                yield float(t),appearance_features(crop_roi(frame,roi)[0])[:2]
                target=next(targets,None)
    finally:cap.release()

def main():
    manifest=json.loads((CLIPS/'manifest.json').read_text())
    if len(manifest)!=15:raise ValueError('Expected 3 strums for each of 5 chords')
    for chord in CHORDS:
        clips=[r for r in manifest if r['chord']==chord]
        if {r['strum'] for r in clips}!={'1','2','3'} or len({r['source_sha256'] for r in clips})!=1:
            raise ValueError('Unexpected grouping')
    rows=[];values=[];background=[]
    for clip in manifest:
        foreground=list(samples(CLIPS/clip['file']))
        control=list(samples(CLIPS/clip['file'],BACKGROUND_ROI))
        assert len(foreground)==len(control)
        for (t,(gray,edge)),(_,bg) in zip(foreground,control):
            rows.append({'file':clip['file'],'source_group':clip['source_group'],'strum':int(clip['strum']),
                         'seconds':t,'chord':clip['chord']})
            values.append(np.r_[gray,edge]);background.append(np.r_[bg[0],bg[1]])
    x=np.asarray(values);bg=np.asarray(background);y=np.array([r['chord'] for r in rows])
    ids={s:np.array([i for i,r in enumerate(rows) if r['strum']==s]) for s in (1,2,3)}
    def weighted(features,weight):return features*np.r_[np.ones(256),np.full(256,weight)]
    def predictions(features,weight,split):
        f=weighted(features,weight)
        return [knn(f[ids[1]],y[ids[1]],f[i],3)[0] for i in ids[split]]
    validation=[{'edge_weight':w,**metrics(y[ids[2]],predictions(x,w,2))} for w in (1.,.25,.5,2.)]
    weight=max(validation,key=lambda m:m['macro_f1'])['edge_weight']
    # Fixed ordering breaks ties; no test scores choose weight, crop, k, or smoothing.
    adapted=predictions(x,weight,3);intensity=predictions(x,0,3)
    old_x,old_y,old_weight,k=load_model(ROOT/'models/appearance.npz')
    original=[knn(old_x,old_y,weighted(x,old_weight)[i],k)[0] for i in ids[3]]
    bg_predictions=predictions(bg,weight,3)
    out=ROOT/'results/recorded';out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(ROOT/'models/recorded.npz',x=weighted(x,weight)[ids[1]],y=y[ids[1]],edge_weight=weight,k=3)
    result={'protocol':__doc__,'roi':ROI,'background_roi':BACKGROUND_ROI,'sample_hz':5,'k':3,
            'edge_weight':weight,'validation':validation,'counts':{str(k):len(v) for k,v in ids.items()},
            'original_image_model':metrics(y[ids[3]],original),'adapted_intensity':metrics(y[ids[3]],intensity),
            'adapted_edges':metrics(y[ids[3]],adapted),'background_control':metrics(y[ids[3]],bg_predictions),
            'independent_source_recordings':5,'independent_test_recordings':0,
            'label_source':'User filenames; audio is separate, not input or ground truth'}
    (out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'sample_manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
    with (out/'test_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['file','seconds','truth','original','intensity','edges','background'])
        for i,a,b,c,d in zip(ids[3],original,intensity,adapted,bg_predictions):w.writerow([rows[i]['file'],rows[i]['seconds'],y[i],a,b,c,d])
    print(json.dumps({k:v for k,v in result.items() if k not in ('validation','protocol')},indent=2))

if __name__=='__main__':main()
