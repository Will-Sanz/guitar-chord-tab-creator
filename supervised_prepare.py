"""Extract a reviewed hold protocol without changing source media or existing outputs."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import cv2
import numpy as np
from core import appearance_features
from online_experiment import check_source
from predict import crop_roi
from supervised_model import prepare_rgb, sha256
from supervised_train import validate_rows

ROOT = Path(__file__).resolve().parent


def validate_holds(protocol):
    holds = protocol['holds']
    if not holds:
        raise ValueError('No holds')
    identities, crops, windows = {}, {}, defaultdict(list)
    for row in holds:
        if row['hold_id'] in identities:
            raise ValueError('Duplicate hold ID')
        identities[row['hold_id']] = row
        if row['split'] not in ('train', 'external') or row['chord'] not in ('C', 'G', 'D'):
            raise ValueError('Invalid hold split or chord')
        if not np.isfinite([row['start'], row['end']]).all() or not 0 <= row['start'] < row['end']:
            raise ValueError('Invalid stable interval')
        if not row.get('label_evidence') or 'release_evidence_seconds' not in row:
            raise ValueError('Missing label/reformation evidence')
        for kind in ('hand', 'context'):
            roi = tuple(row[kind + '_roi'])
            crop_roi(np.zeros((100, 100, 3), np.uint8), roi)
            key = row['setup_id'], kind
            if key in crops and crops[key] != roi:
                raise ValueError('One crop per camera setup across every chord')
            crops[key] = roi
        a,b,c,d = row['hand_roi']; e,f,g,h = row['context_roi']
        if min(c,g)>max(a,e) and min(d,h)>max(b,f):
            raise ValueError('Context overlaps hand ROI')
        windows[row['source_id']].append((row['start'],row['end']))
    for values in windows.values():
        ordered = sorted(values)
        if any(a[1] > b[0] for a,b in zip(ordered,ordered[1:])):
            raise ValueError('Overlapping holds from original recording')
    return holds


def pixel_hash(array):
    import hashlib
    return hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()


def prepare(protocol_path, output, secondary=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Choose a new extraction directory')
    protocol = json.loads(Path(protocol_path).read_text())
    holds = validate_holds(protocol)
    sources = {(s['source_id'],s['video']):s for s in protocol['sources']}
    source_hashes = {}
    specs = []
    for row in holds:
        source = sources.get((row['source_id'],row['video']))
        if not source or source['instructor_id'] != row['instructor_id']:
            raise ValueError('Missing or inconsistent source identity')
        for fraction in (1/3,2/3):
            specs.append({**row, 'seconds':row['start']+(row['end']-row['start'])*fraction,
                          'source_sha256':source['sha256']})
    if secondary:
        old = json.loads((ROOT/'data/online_pilot/protocol_v7.json').read_text())
        old_sources = {s['video']:s for s in old['online_sources']+old['local_sources']}
        for row in json.loads((ROOT/'results/online_pilot_v5/sample_manifest.json').read_text()):
            if row['split'] != 'valid':
                continue
            specs.append({'hold_id':'secondary_'+Path(row['video']).stem, 'instructor_id':'will_sanz',
                          'source_id':row['source_group'],'setup_id':'will_old', 'chord':row['chord'],
                          'split':'secondary','video':row['video'],'seconds':row['seconds'],
                          'hand_roi':row['tight_roi'],'context_roi':row['background_roi'],
                          'source_sha256':old_sources[row['video']]['sha256']})
    for row in specs:
        if row['video'] not in source_hashes:
            source_hashes[row['video']] = check_source(ROOT/row['video'], {'sha256':row['source_sha256']})
        elif source_hashes[row['video']] != row['source_sha256']:
            raise ValueError('Conflicting video hashes')
    arrays = {k:[] for k in ('hand','context','appearance_hand','appearance_context')}
    manifest, pixel_groups, audit = [], {}, defaultdict(list)
    captures = {}
    try:
        for index,row in enumerate(specs):
            if row['video'] not in captures:
                cap = cv2.VideoCapture(str(ROOT/row['video']))
                if not cap.isOpened():
                    raise ValueError('Cannot open '+row['video'])
                captures[row['video']] = cap
            cap = captures[row['video']]
            cap.set(cv2.CAP_PROP_POS_MSEC,float(row['seconds'])*1000)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f'Failed decoding {row["video"]} at {row["seconds"]}')
            digest = pixel_hash(frame)
            if digest in pixel_groups and pixel_groups[digest] != row['hold_id']:
                raise ValueError('Exact decoded frame reused across holds')
            pixel_groups[digest] = row['hold_id']
            record = {**row,'frame_id':f'f{index:04d}','frame_sha256':digest,
                      'source_frame_size':[frame.shape[1],frame.shape[0]]}
            for kind in ('hand','context'):
                crop,box = crop_roi(frame,row[kind+'_roi'])
                image = prepare_rgb(crop)
                gray,edge,_ = appearance_features(crop)
                arrays[kind].append(image);arrays['appearance_'+kind].append(np.r_[gray,edge])
                record[kind+'_crop_sha256'] = pixel_hash(crop)
                record[kind+'_input_sha256'] = pixel_hash(image)
                record[kind+'_pixel_box'] = list(box)
            manifest.append(record)
            audit[row['instructor_id']].append((record,frame,arrays['hand'][-1],arrays['context'][-1]))
    finally:
        for cap in captures.values():
            cap.release()
    validate_rows(manifest)
    output.mkdir(parents=True)
    np.savez_compressed(output/'inputs.npz', **{k:np.asarray(v) for k,v in arrays.items()})
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for instructor, panels in audit.items():
        for page in range((len(panels)+9)//10):
            subset=panels[page*10:(page+1)*10]
            canvas=np.full((len(subset)*250,900,3),240,np.uint8)
            for i,(row,frame,hand,context) in enumerate(subset):
                y=i*250
                factor=min(420/frame.shape[1],224/frame.shape[0]);w=round(frame.shape[1]*factor);h=round(frame.shape[0]*factor)
                canvas[y:y+h,:w]=cv2.resize(frame,(w,h))
                canvas[y:y+224,440:664]=hand[...,::-1];canvas[y:y+224,674:898]=context[...,::-1]
                cv2.putText(canvas,f'{row["frame_id"]} {row["hold_id"]} {row["seconds"]:.3f}s',(4,y+243),0,.5,(0,0,0),1)
            if not cv2.imwrite(str(output/f'{instructor}_{page}.jpg'),canvas):
                raise OSError('Could not write exact input audit')
    summary={'protocol_sha256':sha256(protocol_path),'inputs_sha256':sha256(output/'inputs.npz'),
             'manifest_sha256':sha256(output/'manifest.json'),'source_sha256':source_hashes,
             'frames':dict(Counter(r['split'] for r in manifest)),
             'holds':dict(Counter(r['split'] for r in holds)),
             'code_sha256':{name:sha256(ROOT/name) for name in ('supervised_prepare.py','supervised_model.py','predict.py','core.py')},
             'opencv':cv2.__version__,'numpy':np.__version__,
             'note':'Raw and model-visible images/arrays are local only; copy manifest/summary to tracked evidence after review.'}
    (output/'extraction.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ('frames','holds')},indent=2))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--secondary',action='store_true');args=parser.parse_args()
    prepare(args.protocol,args.output,args.secondary)
