"""Export manually reviewed strum intervals; preserve source groups and originals."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]

def probe(path):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(path)]))

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def export(source,segments,output):
    if output.exists():raise FileExistsError('Choose a new output directory')
    with segments.open(newline='') as f:rows=list(csv.DictReader(f))
    if not rows:raise ValueError('No intervals provided')
    seen=set();sources={}
    for row in rows:
        name=row['source_video'];path=source/name
        if Path(name).name!=name:raise ValueError('Source must be a filename in the source directory')
        if name not in sources:
            info=probe(path);sources[name]=(float(info['format']['duration']),digest(path))
        start,end=float(row['start_seconds']),float(row['end_seconds'])
        if not (math.isfinite(start) and math.isfinite(end) and 0<=start<end<=sources[name][0]):
            raise ValueError(f'Invalid interval: {row}')
        if row['chord'] not in ('G','C','D','Em','Am') or row['strum'] not in ('1','2','3'):
            raise ValueError('Unsupported chord or strum number')
        key=(row['chord'],row['strum'])
        if key in seen:raise ValueError('Duplicate output name')
        seen.add(key)
    output.mkdir(parents=True)
    manifest=[]
    for row in rows:
        name=row['source_video'];start,end=float(row['start_seconds']),float(row['end_seconds'])
        target=output/f"{row['chord']}_strum{row['strum']}.mp4"
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-n','-ss',str(start),'-i',str(source/name),
            '-t',str(end-start),'-map','0:v:0','-map','0:a:0','-map_metadata','-1',
            '-c:v','libx264','-crf','18','-preset','fast','-pix_fmt','yuv420p',
            '-c:a','aac','-b:a','192k','-movflags','+faststart',str(target)],check=True)
        info=probe(target);duration=float(info['format']['duration'])
        # Verify output timing, audio presence, and decoding rather than just file existence.
        assert abs(duration-(end-start))<.15,(target,duration)
        assert {'audio','video'}<={s['codec_type'] for s in info['streams']}
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-i',str(target),'-f','null','-'],check=True)
        manifest.append({**row,'start_seconds':start,'end_seconds':end,'duration_seconds':duration,
            'file':target.name,'source_group':Path(name).stem,'source_sha256':sources[name][1],
            'sha256':digest(target),'label_source':'User-provided chord filename',
            'independent_take':False})
        print(f'{target.name}: {duration:.2f}s',flush=True)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--segments',type=Path,default=ROOT/'data/recorded_strums/segments.csv')
    p.add_argument('--output',type=Path,default=ROOT/'data/recorded_strums/clips')
    args=p.parse_args();export(args.source,args.segments,args.output)
