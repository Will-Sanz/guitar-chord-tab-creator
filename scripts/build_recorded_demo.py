"""Run the trained model on third strums, evaluate every frame, and make an audio demo.

The edited montage has cuts, not continuous chord transitions. Ground-truth labels
are read only for scoring, never passed to the visual prediction function.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import CHORDS,metrics
from predict import run
from recorded_experiment import ROI,CLIPS,ROOT
from audio_check import read_audio,chord_evidence


def main(output):
    output=Path(output)
    if output.exists():raise FileExistsError('Move existing recorded_demo before rebuilding')
    output.mkdir(parents=True)
    parts=[];truth=[];pred=[];clips=[];audio=[]
    for chord in CHORDS:
        source=CLIPS/f'{chord}_strum3.mp4';folder=output/chord
        stats=run(source,folder,ROOT/'models/recorded.npz',ROI)
        with (folder/'predictions.csv').open() as f:rows=list(csv.DictReader(f))
        predictions=[r['smoothed_chord'] for r in rows]
        truth.extend([chord]*len(rows));pred.extend(predictions)
        majority=Counter(predictions).most_common(1)[0][0]
        clips.append({'source':str(source.relative_to(ROOT)),'truth':chord,'majority_prediction':majority,
            'correct_frames':sum(p==chord for p in predictions),'frames':len(rows),
            'accepted_frames':stats['accepted_frames'],'processing_fps':stats['processing_fps_including_encoding']})
        # Re-encode to browser-friendly H.264 and restore the corresponding audio.
        part=output/f'{chord}_annotated.mp4'
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-n','-i',str(folder/'annotated.mp4'),
            '-i',str(source),'-map','0:v:0','-map','1:a:0','-c:v','libx264','-crf','20','-preset','fast',
            '-pix_fmt','yuv420p','-fps_mode','passthrough','-c:a','aac','-b:a','192k','-af','apad','-shortest','-movflags','+faststart',str(part)],check=True)
        from scripts.export_strums import probe
        assert int(next(s for s in probe(part)['streams'] if s['codec_type']=='video')['nb_frames'])==len(rows)
        stats.update(source=str(source.relative_to(ROOT)),chord_accuracy=sum(v==chord for v in predictions)/len(predictions),
            label_source='User-provided chord filename',annotated_output=part.name,
            note='Same-recording third-strum evaluation; not source-disjoint. Timing covers silent annotation; final output restores audio.')
        (folder/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
        parts.append(part)
        y,sr=read_audio(source)
        audio.append({'source':str(source.relative_to(ROOT)),'user_label':chord,'windows':chord_evidence(y,sr)})
        # The muxed H.264 artifact supersedes the intermediate silent video.
        (folder/'annotated.mp4').unlink()
    listing=output/'concat.txt';listing.write_text(''.join(f"file '{p.name}'\n" for p in parts))
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-n','-f','concat','-safe','0',
        '-i',str(listing),'-c','copy','-movflags','+faststart',str(output/'guitar_chord_demo.mp4')],check=True)
    listing.unlink()
    assert int(next(s for s in probe(output/'guitar_chord_demo.mp4')['streams'] if s['codec_type']=='video')['nb_frames'])==len(pred)
    result={'protocol':'Third strum per source, same-recording development holdout; five original single-chord recordings, no independent test recordings.',
        'frames':metrics(truth,pred),'clip_majority_accuracy':sum(r['truth']==r['majority_prediction'] for r in clips)/len(clips),
        'clips':clips,'montage_note':'Edited clips joined with cuts; not a live progression or switch-latency benchmark.',
        'training':'First strums only; second strums select edge weight; fixed 5-frame causal vote.'}
    (output/'evaluation.json').write_text(json.dumps(result,indent=2)+'\n')
    (output/'audio_crosscheck.json').write_text(json.dumps({'warning':'Audio estimates are approximate corroboration, not ground truth or tuning measurements.','clips':audio},indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/recorded_demo')
    main(parser.parse_args().output)
