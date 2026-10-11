"""Extract labeled images from separate raw recordings; never split adjacent frames."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import cv2
from core import CHORDS
from predict import crop_roi

ROOT=Path(__file__).resolve().parent


def validate_rows(rows):
    if not rows:raise ValueError("CSV must contain at least one labeled recording")
    seen=set();hashes=set()
    for r in rows:
        if r['chord'] not in CHORDS or r['split'] not in ('train','valid','test'):
            raise ValueError('Each row needs a supported chord and train/valid/test split')
        p=Path(r['video']).resolve()
        if p in seen:raise ValueError('Use each original recording only once; no within-video split')
        seen.add(p)
        if not p.is_file():raise FileNotFoundError(p)
        with p.open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest in hashes:raise ValueError('Duplicate video bytes under another filename')
        hashes.add(digest)
        start,end=float(r['start']),float(r['end'])
        if not (math.isfinite(start) and math.isfinite(end) and 0<=start<end):raise ValueError('Require 0 <= start < end, in seconds')
        r['video']=str(p)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--roi',nargs=4,type=float,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Choose a new output directory')
    with a.csv.open(newline='') as f:rows=validate_rows(list(csv.DictReader(f)))
    manifest=[];a.output.mkdir(parents=True)
    for take,r in enumerate(rows):
        cap=cv2.VideoCapture(r['video'])
        if not cap.isOpened():raise ValueError(f'Cannot open {r["video"]}')
        fps=cap.get(cv2.CAP_PROP_FPS);duration=cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps if fps>0 else 0
        if float(r['end'])>duration+0.05:cap.release();raise ValueError('Clip interval exceeds video duration')
        t=float(r['start']);sample=0
        try:
            while t<float(r['end']):
                cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,frame=cap.read()
                if not ok:raise ValueError(f'Cannot decode {r["video"]} at {t}')
                crop,_=crop_roi(frame,a.roi)
                dest=a.output/f'take{take:03d}_{sample:04d}.jpg'
                if not cv2.imwrite(str(dest),crop):raise OSError(f'Cannot write {dest}')
                manifest.append({'path':str(dest.resolve()),'split':r['split'],'chord':r['chord'],
                                 'take':take,'source_video':r['video'],'time':t})
                t+=0.5;sample+=1
        finally:cap.release()
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Extracted {len(manifest)} labeled frames. Manifest: {a.output/"manifest.json"}')

if __name__=='__main__':main()
