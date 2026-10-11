"""Independent audio diagnostics: isolated-string tuning and tentative chord evidence.

Audio is never fed into the visual classifier. Chord estimates are not ground truth.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile
import librosa
import numpy as np

STRINGS={'E2':82.4069,'A2':110.0,'D3':146.8324,'G3':195.9977,'B3':246.9417,'E4':329.6276}
NOTES=('C','C#','D','D#','E','F','F#','G','G#','A','A#','B')


def read_audio(path):
    path=Path(path)
    if not path.is_file():raise FileNotFoundError(path)
    # ffmpeg handles video/audio containers uniformly; no microphone or uploads.
    with tempfile.TemporaryDirectory() as tmp:
        wav=Path(tmp)/'audio.wav'
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-i',str(path),'-vn','-ac','1','-ar','22050',str(wav)],check=True)
        return librosa.load(wav,sr=22050,mono=True)


def check_tuning(y,sr,string):
    if string not in STRINGS:raise ValueError('Choose an open string E2 A2 D3 G3 B3 E4')
    y=np.asarray(y,dtype=float)
    if y.ndim!=1 or not np.isfinite(y).all() or sr<8000:raise ValueError('Expected finite mono audio and sample rate >= 8000 Hz')
    target=STRINGS[string]
    result={'string':string,'target_hz':target,'status':'insufficient_signal','measured_hz':None,'cents':None,
            'instruction':'Pluck only the selected open string; mute all other strings. Not valid for chords.',
            'reference':'A4 = 440 Hz; standard guitar tuning'}
    if len(y)<sr*.25 or np.sqrt(np.mean(y*y))<.002:return result
    # Low E needs enough complete periods for a reliable periodicity estimate.
    f0,voiced,prob=librosa.pyin(y,sr=sr,fmin=target/1.25,fmax=target*1.25,
                              frame_length=4096,hop_length=256,resolution=.01)
    good=voiced & np.isfinite(f0) & (prob>=.8)
    result['reliable_frame_fraction']=float(np.mean(good))
    if np.sum(good)<3:return result
    cents=1200*np.log2(f0[good]/target)
    spread=float(np.percentile(cents,90)-np.percentile(cents,10))
    if spread>25:
        result['status']='unstable_pitch';result['spread_cents']=spread;return result
    measured=float(np.median(f0[good]));offset=float(1200*np.log2(measured/target))
    result.update(measured_hz=measured,cents=offset,status='in_tune' if abs(offset)<=5 else ('sharp' if offset>0 else 'flat'))
    return result


def templates():
    names=[];values=[]
    for root,note in enumerate(NOTES):
        for suffix,intervals in [('',[0,4,7]),('m',[0,3,7]),('7',[0,4,7,10])]:
            v=np.zeros(12);v[[(root+i)%12 for i in intervals]]=1
            names.append(note+suffix);values.append(v/np.linalg.norm(v))
    return names,np.asarray(values)


def chord_evidence(y,sr):
    if len(y)<sr:raise ValueError('Need at least one second of audio')
    names,bank=templates()
    chroma=librosa.feature.chroma_stft(y=y,sr=sr,n_fft=4096,hop_length=512,tuning=0,norm=2)
    times=librosa.frames_to_time(np.arange(chroma.shape[1]),sr=sr,hop_length=512)
    rows=[]
    for second in range(int(len(y)/sr)):
        chunk=y[second*sr:(second+1)*sr]
        c=chroma[:,(times>=second)&(times<second+1)].mean(axis=1)
        c/=max(float(np.linalg.norm(c)),1e-9)
        scores=bank@c;best=np.argsort(scores)[::-1][:2]
        margin=float(scores[best[0]]-scores[best[1]])
        quiet=np.sqrt(np.mean(chunk**2))<.002
        estimate='unknown' if quiet or margin<.03 else names[best[0]]
        rows.append({'start_seconds':second,'end_seconds':second+1,'estimate':estimate,
                     'best_candidate':names[best[0]],'runner_up':names[best[1]],
                     'cosine_score':float(scores[best[0]]),'margin':margin,
                     'strongest_pitch_classes':[NOTES[i] for i in np.argsort(c)[::-1][:4]],
                     'quiet':bool(quiet)})
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    tune=sub.add_parser('tune');tune.add_argument('file',type=Path);tune.add_argument('--string',required=True,choices=STRINGS)
    chords=sub.add_parser('chords');chords.add_argument('file',type=Path);chords.add_argument('--visual-csv',type=Path)
    for parser in (tune,chords):parser.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Choose a new output file')
    y,sr=read_audio(a.file)
    if a.command=='tune':result=check_tuning(y,sr,a.string)
    else:
        result={'method':'Untrained 36-template STFT chroma comparison at A440, 1-second windows',
                'warning':'Approximate independent evidence only; not ground-truth chord labels or a string tuner.',
                'windows':chord_evidence(y,sr)}
        if a.visual_csv:
            with a.visual_csv.open() as f:visual=list(csv.DictReader(f))
            for row in result['windows']:
                matched=[v['smoothed_chord'] for v in visual if row['start_seconds']<=float(v['seconds'])<row['end_seconds']]
                if matched:
                    from collections import Counter
                    label=Counter(matched).most_common(1)[0][0];row['visual_majority']=label
                    row['agreement']=None if 'unknown' in (label,row['estimate']) else label==row['estimate']
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
