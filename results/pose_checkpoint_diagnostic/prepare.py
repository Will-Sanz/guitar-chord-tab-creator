"""Freeze a 24-frame hand-pose feasibility set before viewing predictions."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
WORK = ROOT / 'scratch/pose_checkpoint_diagnostic'
ASSIGNMENT = Path('/Users/willsanz/Downloads/Project_7_Hand_Pose_2D_v2')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    if (OUT / 'procedure.json').exists() or WORK.exists():
        raise FileExistsError('Refusing to overwrite a frozen experiment')
    manifest_path = ROOT / 'results/online_pilot_v7/sample_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    groups = defaultdict(list)
    for i, row in enumerate(manifest):
        groups[(row['creator_group'], row['chord'])].append((i, row))
    selected = []
    for key, rows in sorted(groups.items()):
        for q in (.25, .75):
            i, row = rows[int(len(rows) * q)]
            selected.append({'id': f'f{i:03}', 'manifest_index': i, **row})
    assert len(selected) == 24 and len({r['id'] for r in selected}) == 24
    required = ['CIS_5810_Project_7.ipynb', 'dataset/data_util.py', 'dataset/dataset.py',
                'utils/function.py', 'utils/loss.py', 'output/2026-11-07-13-46/final_state.pth.tar']
    footprint = {str(p.relative_to(ASSIGNMENT)): [p.stat().st_size, p.stat().st_mtime_ns]
                 for p in ASSIGNMENT.rglob('*') if p.is_file()}
    frozen = {'date': '2026-11-07', 'status': 'Frozen before model predictions',
              'purpose': 'Manual-hand-box pose feasibility, not chord accuracy or automatic localization',
              'selection': 'For each V7 creator/chord group in manifest order, indices floor(n*.25), floor(n*.75)',
              'manifest_sha256': sha(manifest_path), 'frames': selected,
              'assignment_root': str(ASSIGNMENT),
              'assignment_sha256': {name: sha(ASSIGNMENT / name) for name in required},
              'assignment_file_count': len(footprint),
              'mediapipe_asset_sha256': sha(ROOT / 'models/hand_landmarker.task'),
              'reference': 'Two AI annotators label 12 frames each, independently reviewed before predictions. Provisional, not human ground truth. Only unambiguous visible wrist0 and tips4/8/12/16/20. Hidden/uncertain points null. Manual hand box covers visible hand. No inference visibility mask.',
              'preprocessing': 'Review canvas: existing broad ROI expanded25% per side, clamped, uniformly fit into640square with black margins. Hand box expanded to square then1.25context as assignment. Identical physical hand field for both: direct bilinear affine warp to112 for checkpoint RGB/ImageNet normalization, and448 for primaryMP. SecondaryMP sees identical112 pixel input. No rectangular stretching.',
              'models': 'Assignment best-validation checkpoint, frozen weights, eval mode, no fine-tuning. MP existing IMAGE defaults,num_hands2. Select largest candidate. No thresholds or handedness tuning.',
              'metrics': {'points': [0,4,8,12,16,20], 'normalizer': 'Longest side of unexpanded manual hand box in review-canvas pixels',
                          'pck_thresholds': [.1,.2], 'misses': 'No MP detection counts as a miss for every visible reference point',
                          'error': 'Median normalized error conditional on an output, separated from raw-output coverage',
                          'adequate_frame': 'At least3 visible reference points including2 tips, with at least75% of those references within.10. Retain other frames as unscorable, not removed from24.',
                          'breakdowns': 'All24 and creator/chord; wrist and fingertips separate'},
              'no_search': True, 'reserved_footage_used': False, 'chord_classifier_changed': False}
    WORK.mkdir(parents=True)
    (WORK / 'review').mkdir()
    (WORK / 'assignment_footprint.json').write_text(json.dumps(footprint,sort_keys=True)+'\n')
    frozen['assignment_footprint_sha256'] = sha(WORK / 'assignment_footprint.json')
    for row in selected:
        cap = cv2.VideoCapture(str(ROOT / row['video']))
        cap.set(cv2.CAP_PROP_POS_MSEC, row['seconds'] * 1000)
        ok, frame = cap.read(); cap.release()
        if not ok:
            raise ValueError(f"Cannot decode {row['id']}")
        row['decoded_sha256'] = hashlib.sha256(str(frame.shape).encode() + frame.tobytes()).hexdigest()
        h, w = frame.shape[:2]
        x0,y0,x1,y1 = row['broad_roi']; dx=(x1-x0)*.25;dy=(y1-y0)*.25
        box = [int(max(0,x0-dx)*w),int(max(0,y0-dy)*h),int(min(1,x1+dx)*w),int(min(1,y1+dy)*h)]
        a,b,c,d = box;crop=frame[b:d,a:c];scale=min(640/crop.shape[1],640/crop.shape[0])
        ww,hh=round(crop.shape[1]*scale),round(crop.shape[0]*scale);px=(640-ww)//2;py=(640-hh)//2
        canvas=np.zeros((640,640,3),np.uint8);canvas[py:py+hh,px:px+ww]=cv2.resize(crop,(ww,hh))
        path=WORK/'review'/f"{row['id']}.png"
        assert cv2.imwrite(str(path),canvas)
        row['review_sha256']=sha(path);row['review_mapping']={'source_box':box,'scaled_size':[ww,hh],'offset':[px,py]}
    (OUT/'procedure.json').write_text(json.dumps(frozen,indent=2)+'\n')
    print(json.dumps({'frames':len(selected),'procedure_sha256':sha(OUT/'procedure.json'),'assignment_files':len(footprint)},indent=2))


if __name__ == '__main__':
    main()
