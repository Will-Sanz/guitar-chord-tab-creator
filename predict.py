"""Export an annotated real video, chord timeline, and reference tabs."""
import argparse
import csv
import json
from pathlib import Path
import time
import cv2
import numpy as np
from core import CHORDS, UNKNOWN, knn, VoteFilter, reference_tab, appearance_features

ROOT=Path(__file__).resolve().parent


def load_model(path):
    with np.load(path,allow_pickle=False) as m:
        x,y,w,k=m['x'],m['y'],float(m['edge_weight']),int(m['k'])
    if x.ndim!=2 or x.shape[1]!=512 or y.ndim!=1 or y.dtype.kind not in 'US' or len(x)!=len(y) or not len(x) or not np.isfinite(x).all():
        raise ValueError('Invalid appearance model dimensions or values')
    if len(set(y.tolist()))<2 or not set(y.tolist()).issubset(CHORDS) or not np.isfinite(w) or w<0 or k<1:
        raise ValueError('Invalid model classes or settings')
    return x,y,w,k


def crop_roi(frame,roi):
    x0,y0,x1,y1=roi
    if not (0<=x0<x1<=1 and 0<=y0<y1<=1):raise ValueError('ROI must satisfy 0<=x0<x1<=1, 0<=y0<y1<=1')
    h,w=frame.shape[:2];box=(int(x0*w),int(y0*h),int(x1*w),int(y1*h))
    a,b,c,d=box;crop=frame[b:d,a:c]
    if not crop.size:raise ValueError('ROI contains no pixels')
    return crop,box


def run(video,output,model,roi,window=5,min_vote=2/3):
    output=Path(output)
    if output.exists():raise FileExistsError(f'{output} exists; choose a new output directory')
    neural=Path(model).suffix.lower()=='.pt'
    if neural:
        from supervised_model import ChordPredictor, prepare_rgb, sha256
        predictor=ChordPredictor(model);supported=list(predictor.labels);weight=None
    else:
        x,y,weight,k=load_model(model)
        supported=[chord for chord in CHORDS if chord in y]
    smooth=VoteFilter(window)
    if not 0<=min_vote<=1:raise ValueError('min_vote must be in [0,1]')
    crop_roi(np.zeros((100,100,3),np.uint8),roi)
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():raise ValueError(f'Cannot open video: {video}')
    fps=float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps<=0 or fps>240:
        cap.release();raise ValueError('Video has unsupported frame rate')
    output.mkdir(parents=True)
    writer=cv2.VideoWriter(str(output/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(960,960))
    if not writer.isOpened():cap.release();raise RuntimeError('MP4 encoder unavailable')
    count=0;accepted=0;rows=[];events=[];previous=None;last_timestamp=-1
    started=time.perf_counter()
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            # VideoWriter uses the source nominal FPS; preserve decoded times in CSV.
            timestamp=float(cap.get(cv2.CAP_PROP_POS_MSEC))
            if not np.isfinite(timestamp) or timestamp<=last_timestamp:timestamp=count*1000/fps
            ms=max(last_timestamp+1,int(round(timestamp)));last_timestamp=ms
            crop,box=crop_roi(frame,roi)
            if neural:
                raw,vote,_=predictor.predict_bgr(crop)
                thumb=cv2.resize(prepare_rgb(crop)[...,::-1],(112,112),interpolation=cv2.INTER_AREA)
            else:
                intensity,edges,edge_map=appearance_features(crop)
                raw,vote,distance=knn(x,y,np.r_[intensity,weight*edges],k)
                thumb=cv2.cvtColor(cv2.resize(edge_map,(112,112),interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
            if vote<min_vote or cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY).std()<2:raw=UNKNOWN
            else:accepted+=1
            label=smooth.update(raw);t=ms/1000
            rows.append([round(t,3),raw,label,round(vote,4)]+([] if neural else [distance]))
            if label!=previous:
                events.append({'start_seconds':round(t,3),'chord':label,'reference_tab':reference_tab(label)})
                previous=label
            a,b,c,d=box;cv2.rectangle(frame,(a,b),(c,d),(90,220,170),2)
            canvas=np.full((960,960,3),(29,34,31),np.uint8)
            factor=min(960/frame.shape[1],640/frame.shape[0]);ww=int(frame.shape[1]*factor);hh=int(frame.shape[0]*factor)
            px=(960-ww)//2;py=(640-hh)//2
            canvas[py:py+hh,px:px+ww]=cv2.resize(frame,(ww,hh))
            cv2.putText(canvas,f'Chord estimate: {label}  |  {t:.1f}s',(22,677),0,.8,(120,240,190),2)
            cv2.putText(canvas,'Experimental | supported chords: '+' '.join(supported),(22,711),0,.58,(235,235,235),1)
            cv2.putText(canvas,'Reference fingering; exact played notes are not inferred.',(22,745),0,.53,(205,205,205),1)
            score_name='Max softmax' if neural else 'Neighbor agreement'
            cv2.putText(canvas,f'{score_name}: {vote:.0%} (not calibrated confidence)',(22,777),0,.48,(180,180,180),1)
            canvas[808:920,830:942]=thumb
            for line_index,line in enumerate(reference_tab(label).splitlines()):
                cv2.putText(canvas,line,(28,806+23*line_index),cv2.FONT_HERSHEY_SIMPLEX,.60,(235,235,235),1)
            cv2.putText(canvas,'Model input' if neural else 'Canny edges',(820,946),0,.42,(180,180,180),1)
            writer.write(canvas);count+=1
            if count%250==0:print(f'Processed {count} frames',flush=True)
    finally:
        cap.release();writer.release()
    if not count:raise ValueError('Video contains no decodable frames')
    elapsed=time.perf_counter()-started
    with (output/'predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['seconds','raw_chord','smoothed_chord']+(['uncalibrated_max_softmax'] if neural else ['neighbor_agreement','nearest_distance']));w.writerows(rows)
    (output/'timeline.json').write_text(json.dumps(events,indent=2)+'\n')
    (output/'reference_tabs.txt').write_text('Reference fingerings, not recovered note-level tablature. Standard tuning; no capo.\n\n'+'\n\n'.join(f'{e["start_seconds"]:.2f}s {e["chord"]}\n{e["reference_tab"]}' for e in events)+'\n')
    stats={'source':str(video),'frames':count,'fps':fps,'accepted_frames':accepted,
           'elapsed_seconds':elapsed,'processing_fps_including_encoding':count/elapsed,
           'edge_weight':weight,'window_frames':window,'roi':roi,'min_neighbor_agreement':min_vote,'supported_chords':supported,
           'chord_accuracy':None,'note':'Unlabeled video: runtime demonstration only, not accuracy evidence. Output is silent and nominal constant frame rate.'}
    if neural:
        stats.pop('edge_weight');stats.pop('min_neighbor_agreement')
        stats.update(model_type='supervised_mobilenet_v2',model_sha256=sha256(model),
                     model_metadata=predictor.metadata,min_max_softmax=min_vote)
    (output/'summary.json').write_text(json.dumps(stats,indent=2)+'\n');print(json.dumps(stats,indent=2))
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',type=Path,default=ROOT/'models/recorded.npz')
    p.add_argument('--roi',nargs=4,type=float,required=True,metavar=('X0','Y0','X1','Y1'),help='Normalized fixed hand/fretboard crop; match training framing.')
    p.add_argument('--window',type=int,default=5);p.add_argument('--min-vote',type=float,default=2/3,help='Minimum neighbor agreement, or uncalibrated max-softmax for .pt models.')
    a=p.parse_args();run(a.video,a.output,a.model,a.roi,a.window,a.min_vote)

if __name__=='__main__':main()
