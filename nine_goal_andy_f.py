"""Add a reviewed F shape for the same licensed performer as the seven-chord set."""
import json
from pathlib import Path
import cv2
import numpy as np
from guifir_pose import JointEstimator
from joint_graph_experiment import assets_check
from nine_goal_native import native_hand_field
from nine_goal_train import WORK
from predict import crop_roi
from supervised_model import prepare_rgb, sha256
from train_basic_chords import save


def main():
    root = Path('results/nine_goal_2026_11_11'); target = WORK / 'andy_F_inputs.npz'
    if target.exists(): raise FileExistsError('Preserve first additional F cohort')
    metadata = WORK / 'andyF.info.json'; meta = json.loads(metadata.read_text()); original = json.loads((WORK / 'andy7.info.json').read_text())
    if meta['id'] != 'qX1V3PEEwzs' or meta['channel_id'] != original['channel_id'] or meta.get('license') != 'Creative Commons Attribution license (reuse allowed)':
        raise ValueError('Wrong source/performer or missing reuse license')
    assets_check(); cv2.setNumThreads(2); estimator = JointEstimator(); region = (.30, .10, .80, .98)
    video = WORK / 'andyF.mp4'; cap = cv2.VideoCapture(str(video)); rows, images, available, gallery = [], [], [], []
    try:
        for sample in range(10):
            seconds = 55 + sample / 5; cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000); ok, frame = cap.read()
            if not ok: raise ValueError('Failed native F decode')
            image, aligned = native_hand_field(frame, region, estimator); images.append(image); available.append(aligned)
            rows.append({'chord': 'F', 'corpus': 'andy7', 'instructor_id': meta['channel_id'], 'group': 'andy_added_F',
                'hold_id': 'andy_added_F', 'seconds': seconds, 'roi': region, 'video_id': meta['id']})
            if sample in (0, 9):
                tile = np.concatenate([prepare_rgb(crop_roi(frame, region)[0]), image], 1); cv2.putText(tile, str(seconds), (3, 18), 0, .5, (255, 0, 0), 1); gallery.append(tile[..., ::-1])
    finally: cap.release()
    assert len(rows) == len(images) == 10
    np.savez_compressed(target, images=np.stack(images)); save(WORK / 'andy_F_rows.json', rows)
    save(root / 'andy_F_freeze.json', {'source': {'id': meta['id'], 'creator': meta['channel'], 'title': meta['title'], 'license': meta['license'],
        'url': 'https://www.youtube.com/watch?v=' + meta['id'], 'video_sha256': sha256(video), 'metadata_sha256': sha256(metadata)},
        'inputs_sha256': sha256(target), 'rows_sha256': sha256(WORK / 'andy_F_rows.json'), 'code_sha256': sha256(__file__),
        'native_preprocessor_sha256': sha256('nine_goal_native.py'), 'fields': 10, 'holds': 1, 'aligned_fields': int(sum(available)),
        'review_status': 'Review exact first/last first-position F barre crops before fitting'})
    cv2.imwrite(str(WORK / 'andy_F_admission_review.jpg'), np.concatenate(gallery, 0))
    print('Additional F prepared; exact crop review required.', flush=True)


if __name__ == '__main__': main()
