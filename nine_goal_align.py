"""Canonicalize hand scale/orientation without using chord labels or test scores."""
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
from guifir_pose import JointEstimator
from joint_graph_experiment import assets_check
from joint_world_probe import align_hand
from nine_goal_train import data, WORK
from supervised_model import sha256
from train_basic_chords import save


def main():
    target = WORK / 'aligned_inputs.npz'
    if target.exists(): raise FileExistsError('Preserve first canonical input cache')
    rows, images, validation, vimages = data()
    extra = WORK / 'licensed_expanded_inputs.npz'; rowfile = WORK / 'licensed_expanded_rows.json'
    freeze = json.loads(Path('results/nine_goal_2026_11_11/licensed_expanded_input_freeze.json').read_text())
    assert sha256(extra) == freeze['inputs_sha256'] and sha256(rowfile) == freeze['rows_sha256']
    rows += json.loads(rowfile.read_text())
    with np.load(extra, allow_pickle=False) as z: images = np.concatenate([images, z['images']])
    assets_check(); cv2.setNumThreads(2); estimator = JointEstimator()
    fields = np.concatenate([images, vimages]); aligned = []; available = []; angles = []; scales = []
    started = time.monotonic()
    for i, image in enumerate(fields):
        points = estimator.predict(image); result = image; ok = False
        if points is not None:
            try:
                field, _ = align_hand(image, points)
                if field.std() > 3:
                    # shortcut: cached source resolution is224; canonical zoom cannot restore missing detail.
                    result = cv2.resize(field, (224, 224), interpolation=cv2.INTER_LINEAR); ok = True
                    vector = points[9, :2] - points[0, :2]
                    angles.append(float(np.degrees(np.arctan2(vector[1], vector[0]))))
                    scales.append(float(np.linalg.norm(vector) / 224))
            except ValueError: pass
        aligned.append(result); available.append(ok)
        if i % 500 == 0: print('Canonical fields', i, '/', len(fields), flush=True)
    aligned = np.stack(aligned); available = np.array(available)
    digest = lambda fields: {hashlib.sha256(im.tobytes()).hexdigest() for im in fields}
    assert not digest(aligned[:len(images)]) & digest(aligned[len(images):])
    assert aligned.shape == fields.shape and aligned.dtype == np.uint8
    identity = sha256(extra) + sha256('scratch/ta_edges_20261111/inputs.npz') + sha256('scratch/balanced_nine_20261111/inputs.npz')
    np.savez_compressed(target, images=aligned, available=available, training_fields=np.array(len(images)), identity=np.array(identity))
    save(Path('results/nine_goal_2026_11_11/alignment.json'), {'input_identity': identity, 'cache_sha256': sha256(target), 'code_sha256': sha256(__file__),
        'training_fields': len(images), 'validation_fields': len(vimages), 'training_aligned': int(available[:len(images)].sum()),
        'validation_aligned': int(available[len(images):].sum()), 'fallback': 'Original input on missing/degenerate pose; no evaluation fields excluded',
        'degrees_quantiles': np.quantile(angles, [0, .25, .5, .75, 1]).tolist(), 'palm_scale_quantiles': np.quantile(scales, [0, .25, .5, .75, 1]).tolist(),
        'seconds': time.monotonic()-started, 'final_test_opened': False})
    chosen = np.linspace(len(images), len(aligned)-1, 12).astype(int)
    cv2.imwrite(str(WORK / 'alignment_review.jpg'), np.concatenate([np.concatenate([np.concatenate([fields[i], aligned[i]], 1) for i in chosen[s:s+3]], 1) for s in range(0,12,3)], 0)[..., ::-1])


if __name__ == '__main__': main()
