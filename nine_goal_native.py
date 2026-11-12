"""Crop canonical hands from original pixels, not already-downsampled classifier inputs."""
import json
from pathlib import Path
import cv2
import numpy as np
from balanced_nine import inputs, WORK as EVAL_WORK
from guifir_pose import JointEstimator
from joint_graph_experiment import assets_check
from joint_world_probe import align_hand
from nine_goal_train import WORK
from predict import crop_roi
from supervised_model import prepare_rgb, sha256
from train_basic_chords import save

OUT = Path('results/nine_goal_2026_11_11')


def native_hand_field(bgr, region, estimator):
    crop, _ = crop_roi(bgr, region); prepared = prepare_rgb(crop)
    points = estimator.predict(prepared)
    if points is None: return prepared, False
    h, w = crop.shape[:2]; scale = 224 / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    points = points.copy()
    points[:, 0] = (points[:, 0] - (224 - nw) // 2) * w / nw
    points[:, 1] = (points[:, 1] - (224 - nh) // 2) * h / nh
    try:
        field, _ = align_hand(crop[..., ::-1].copy(), points)
    except ValueError: return prepared, False
    if field.std() <= 3: return prepared, False
    return cv2.resize(field, (224, 224), interpolation=cv2.INTER_LINEAR), True


def main():
    target = WORK / 'native_inputs.npz'
    if target.exists(): raise FileExistsError('Preserve first native-resolution comparison')
    audit = json.loads((OUT / 'alignment.json').read_text())
    assert sha256(WORK / 'aligned_inputs.npz') == audit['cache_sha256']
    with np.load(WORK / 'aligned_inputs.npz', allow_pickle=False) as z:
        fields = z['images'].copy(); count = int(z['training_fields'])
    assets_check(); cv2.setNumThreads(2); estimator = JointEstimator(); sources = {}; replacements = []; available = []
    photo = json.loads((WORK / 'F_manifest.json').read_text())['rows']
    for offset, row in enumerate(photo):
        assert sha256(row['path']) == row['sha256']
        im = cv2.imread(row['path'])
        if im is None: raise ValueError('Unreadable native F photograph')
        fields[count - 260 - len(photo) + offset], ok = native_hand_field(im, (0, 0, 1, 1), estimator)
        replacements.append(count - 260 - len(photo) + offset); available.append(ok)
    train_sources = json.loads((OUT / 'licensed_expanded_sources.json').read_text())
    train_rows = json.loads((WORK / 'licensed_expanded_rows.json').read_text())
    with np.load(WORK / 'licensed_expanded_inputs.npz', allow_pickle=False) as z: train_original = z['images']
    validation, original = inputs(); eval_sources = json.loads(Path('results/balanced_nine_2026_11_11/admitted_sources.json').read_text())
    for name, source in {**train_sources, **eval_sources}.items():
        training = name in train_sources
        video = (WORK if training else EVAL_WORK) / (name + '.mp4')
        assert sha256(video) == source['video_sha256']
        sources[name] = source['video_sha256']; cap = cv2.VideoCapture(str(video))
        rows = train_rows if training else validation
        try:
            for i, row in enumerate(rows):
                if (row.get('corpus') if training else row['source']) != name: continue
                cap.set(cv2.CAP_PROP_POS_MSEC, row['seconds'] * 1000); ok, frame = cap.read()
                if not ok: raise ValueError('Native field decode failed')
                region = row['roi']; prepared = prepare_rgb(crop_roi(frame, region)[0])
                np.testing.assert_array_equal(prepared, (train_original if training else original)[i])
                index = count - 260 + i if training else count + i
                fields[index], aligned = native_hand_field(frame, region, estimator)
                replacements.append(index); available.append(aligned)
        finally: cap.release()
    assert len(replacements) == 428 and len(set(replacements)) == 428
    assert fields.shape == (3049, 224, 224, 3)
    np.savez_compressed(target, images=fields, training_fields=np.array(count), parent_sha256=np.array(audit['cache_sha256']))
    save(OUT / 'native_inputs.json', {'cache_sha256': sha256(target), 'code_sha256': sha256(__file__),
        'parent_sha256': audit['cache_sha256'], 'native_training_fields': 293, 'native_validation_fields': 135,
        'native_alignment_available': int(sum(available)), 'fallback': 'Original prepared field; no units excluded',
        'decoded_original_inputs_match_frozen_pixels': True, 'sources': sources, 'final_test_opened': False,
        'limits': 'Legacy training fields without mapped originals remain at cached resolution; no recovered detail claimed for them.'})
    print('Native crops prepared:293training +135development; original decoded pixels verified.', flush=True)


if __name__ == '__main__': main()
