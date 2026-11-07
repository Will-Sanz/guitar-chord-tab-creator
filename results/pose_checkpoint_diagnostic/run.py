"""Frozen checkpoint versus MediaPipe on the same manually specified hand field."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
WORK = ROOT / 'scratch/pose_checkpoint_diagnostic'
POINTS = (0, 4, 8, 12, 16, 20)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def read(name):
    return json.loads((OUT / name).read_text())


def save(name, value):
    path = OUT / name
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def verify():
    p = read('procedure.json')
    assert sha(Path(__file__)) == p['runner_sha256']
    assert sha(ROOT/'results/online_pilot_v7/sample_manifest.json') == p['manifest_sha256']
    assert len(p['frames']) == 24 and len({r['id'] for r in p['frames']}) == 24
    base = Path(p['assignment_root'])
    for name, expected in p['assignment_sha256'].items():
        assert sha(base / name) == expected, name
    assert sha(ROOT / 'models/hand_landmarker.task') == p['mediapipe_asset_sha256']
    return p


def matrix(box, size):
    a,b,c,d = box
    if not (0 <= a < c <= 640 and 0 <= b < d <= 640):
        raise ValueError('Hand box must be within the review canvas')
    side = max(c-a, d-b) * 1.25
    scale = size / side
    return np.array([[scale, 0, size/2 - (a+c)/2*scale],
                     [0, scale, size/2 - (b+d)/2*scale]], np.float64)


def transform(points, affine):
    return np.c_[np.asarray(points), np.ones(len(points))] @ affine.T


def self_check():
    box = [100, 140, 300, 240]
    m = matrix(box, 112)
    assert np.allclose(transform([[200, 190]], m), [[56,56]])
    corners = np.array([[100,140],[300,240]], np.float64)
    assert np.allclose(transform(transform(corners,m),cv2.invertAffineTransform(m)),corners)
    assert np.allclose(matrix(box,448),m*4)
    pred = np.zeros((21,2)); refs = {'0':[0,0], '4':[20,0], '8':[0,20]}
    score = point_scores(pred,refs,200)
    assert len(score)==3 and all(v['hit_10'] for v in score)
    missing = point_scores(None,refs,200)
    assert len(missing)==3 and not any(v['hit_20'] for v in missing)


def crops():
    p = verify()
    refs = read('references_frozen.json')
    assert len(refs) == 24
    assert {r['id'] for r in refs} == {r['id'] for r in p['frames']}
    refmap = {r['id']:r for r in refs}
    target = WORK / 'crops'
    target.mkdir()
    hashes = {}
    # Recheck source video hashes against the existing source protocol.
    source = json.loads((ROOT/'data/online_pilot/protocol_v7.json').read_text())
    expected = {s['video']:s['sha256'] for s in source['online_sources']+source['local_sources']}
    for video in sorted({r['video'] for r in p['frames']}):
        hashes[video] = sha(ROOT/video)
        assert hashes[video] == expected[video], video
    records=[]
    for row in p['frames']:
        path=WORK/'review'/f"{row['id']}.png"
        assert sha(path)==row['review_sha256']
        image=cv2.imread(str(path));ref=refmap[row['id']]
        assert set(ref['points']) == {str(i) for i in POINTS}
        for point in ref['points'].values():
            assert point is None or (len(point)==2 and np.isfinite(point).all() and all(0<=v<=640 for v in point))
            if point is not None:
                a,b,c,d=ref['hand_bbox']
                assert a<=point[0]<=c and b<=point[1]<=d
        for size in (112,448):
            crop=cv2.warpAffine(image,matrix(ref['hand_bbox'],size),(size,size),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            dest=target/f"{row['id']}_{size}.png"
            assert cv2.imwrite(str(dest),crop)
        records.append({'id':row['id'],'box':ref['hand_bbox'],
                        'input_112_sha256':sha(target/f"{row['id']}_112.png"),
                        'input_448_sha256':sha(target/f"{row['id']}_448.png")})
    save('frozen_inputs.json',{'procedure_sha256':sha(OUT/'procedure.json'),
                             'reference_sha256':sha(OUT/'references_frozen.json'),
                             'source_sha256':hashes,'inputs':records})


def inputs():
    verify()
    frozen=read('frozen_inputs.json')
    assert len(frozen['inputs']) == 24 and len({r['id'] for r in frozen['inputs']}) == 24
    assert sha(OUT/'procedure.json')==frozen['procedure_sha256']
    assert sha(OUT/'references_frozen.json')==frozen['reference_sha256']
    for row in frozen['inputs']:
        for size in (112,448):
            assert sha(WORK/'crops'/f"{row['id']}_{size}.png")==row[f'input_{size}_sha256']
    return frozen['inputs']


def unet():
    import torch
    from torch import nn
    torch.set_num_threads(2)
    p=verify();rows=inputs();notebook=json.loads((Path(p['assignment_root'])/'CIS_5810_Project_7.ipynb').read_text())
    source='\n'.join(''.join(c.get('source',[])) for c in notebook['cells'] if c['cell_type']=='code' and 'class ShallowUNet' in ''.join(c.get('source',[])))
    tree=ast.parse(source)
    assert all(isinstance(n,ast.ClassDef) and n.name in ('ConvBlock','ShallowUNet') for n in tree.body)
    namespace={'torch':torch,'nn':nn}
    exec(compile(tree,'<read-only assignment architecture>','exec'),namespace)
    model=namespace['ShallowUNet']()
    checkpoint=Path(p['assignment_root'])/'output/2026-11-07-13-46/final_state.pth.tar'
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    model.eval();predictions=[]
    mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None]
    refs={r['id']:r for r in read('references_frozen.json')}
    with torch.inference_mode():
        for row in rows:
            bgr=cv2.imread(str(WORK/'crops'/f"{row['id']}_112.png"))
            rgb=np.ascontiguousarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            x=(torch.from_numpy(rgb).permute(2,0,1).float()/255-mean)/std
            hm=model(x[None])[0].numpy();assert hm.shape==(21,112,112) and np.isfinite(hm).all()
            flat=hm.reshape(21,-1);idx=flat.argmax(1);xy=np.c_[idx%112,idx//112]
            review=transform(xy,cv2.invertAffineTransform(matrix(refs[row['id']]['hand_bbox'],112)))
            predictions.append({'id':row['id'],'points':review.tolist(),'heatmap_peaks':flat.max(1).tolist()})
    save('unet_predictions.json',{'runtime':{'torch':torch.__version__,'device':'cpu','threads':2},'predictions':predictions})


def mediapipe():
    import mediapipe as mp
    from vision import make_detector
    rows=inputs();refs={r['id']:r for r in read('references_frozen.json')}
    out={}
    with make_detector(video=False) as detector:
        for size in (448,112):
            predictions=[]
            for row in rows:
                bgr=cv2.imread(str(WORK/'crops'/f"{row['id']}_{size}.png"))
                rgb=np.ascontiguousarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
                result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
                points=None
                if result.hand_landmarks:
                    def area(hand):
                        xy=np.array([[p.x,p.y] for p in hand]);return float(np.prod(xy.max(0)-xy.min(0)))
                    hand=max(result.hand_landmarks,key=area)
                    xy=np.array([[p.x,p.y] for p in hand])*size
                    points=transform(xy,cv2.invertAffineTransform(matrix(refs[row['id']]['hand_bbox'],size))).tolist()
                predictions.append({'id':row['id'],'hand_count':len(result.hand_landmarks),'points':points})
            out[str(size)]=predictions
    save('mediapipe_predictions.json',{'runtime':{'mediapipe':mp.__version__,'opencv':cv2.__version__},'predictions':out})


def point_scores(pred,refs,normalizer):
    scores=[]
    for joint,point in refs.items():
        if point is None:
            continue
        error=None if pred is None else float(np.linalg.norm(np.asarray(pred)[int(joint)]-point)/normalizer)
        scores.append({'joint':int(joint),'error':error,'hit_10':error is not None and error<=.1+1e-12,
                       'hit_20':error is not None and error<=.2+1e-12})
    return scores


def summarize(rows):
    points=[p for row in rows for p in row['point_scores']]
    def group(values):
        errors=[p['error'] for p in values if p['error'] is not None]
        return {'references':len(values),'hits_10':sum(p['hit_10'] for p in values),
                'hits_20':sum(p['hit_20'] for p in values),
                'median_error_conditional':float(np.median(errors)) if errors else None}
    return {'frames':len(rows),'raw_outputs':sum(r['raw_output'] for r in rows),
            'reference_scorable_frames':sum(r['scorable'] for r in rows),
            'reference_adequate_frames':sum(r['adequate'] for r in rows),
            'all_points':group(points),'wrist':group([p for p in points if p['joint']==0]),
            'fingertips':group([p for p in points if p['joint']!=0])}


def score():
    p=verify();inputs();refs={r['id']:r for r in read('references_frozen.json')}
    methods={'unet':read('unet_predictions.json')['predictions']}
    methods.update({'mediapipe_'+k:v for k,v in read('mediapipe_predictions.json')['predictions'].items()})
    metrics={};details={}
    frame_map={r['id']:r for r in p['frames']}
    for method,preds in methods.items():
        assert {r['id'] for r in preds}==set(frame_map)
        assert len(preds)==len(frame_map)
        rows=[]
        for pred in preds:
            ref=refs[pred['id']];a,b,c,d=ref['hand_bbox'];values=point_scores(pred['points'],ref['points'],max(c-a,d-b))
            scorable=len(values)>=3 and sum(v['joint']!=0 for v in values)>=2
            rows.append({'id':pred['id'],'creator':frame_map[pred['id']]['creator_group'],
                         'chord':frame_map[pred['id']]['chord'],'raw_output':pred['points'] is not None,
                         'scorable':scorable,'adequate':scorable and sum(v['hit_10'] for v in values)/len(values)>=.75,
                         'point_scores':values})
        metrics[method]={'all':summarize(rows),
                         'by_creator':{g:summarize([r for r in rows if r['creator']==g]) for g in sorted({r['creator'] for r in rows})},
                         'by_chord':{g:summarize([r for r in rows if r['chord']==g]) for g in ('G','C','D')}}
        details[method]=rows
    save('metrics.json',metrics);save('point_errors.json',details)
    print(json.dumps(metrics,indent=2))


def unchanged():
    p=verify();base=Path(p['assignment_root']);f=WORK/'assignment_footprint.json'
    assert sha(f)==p['assignment_footprint_sha256']
    before=json.loads(f.read_text());after={str(x.relative_to(base)):[x.stat().st_size,x.stat().st_mtime_ns] for x in base.rglob('*') if x.is_file()}
    assert before==after,'Assignment file set/size/mtime changed'
    save('assignment_unchanged.json',{'critical_file_hashes_verified':p['assignment_sha256'],
                                   'all_file_footprints_unchanged':len(after),'status':'unchanged'})
    print('Assignment unchanged:',len(after),'files')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['self-check','crops','unet','mediapipe','score','unchanged'])
    args=parser.parse_args()
    self_check()
    if args.stage!='self-check':
        globals()[args.stage]()
