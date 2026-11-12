"""Estimate joints and board geometry before resizing away original video detail."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import nine_joint_specialists as experiment
from joint_graph_experiment import assets_check
from joint_world_experiment import Encoder, combine
from joint_world_probe import align_hand
from guifir_pose import board_relationships
from guifir_grid import refined_features, hand_fret_profile
from neck_reference import wire_bounds, update_features
from predict import crop_roi
from supervised_model import prepare_rgb, sha256
from train_basic_chords import save

OUT = experiment.ROOT / 'specialists_native_2026_11_12'
WORK = experiment.WORK
PARENT = experiment.PARENT


def prepare():
    if (OUT / 'inputs.json').exists(): raise FileExistsError('Preserve native-resolution comparison')
    audit = json.loads((experiment.ROOT / 'specialists_2026_11_12/inputs.json').read_text())
    assert sha256(WORK / 'features.npz') == audit['feature_sha256'] and sha256(WORK / 'images.npz') == audit['images_sha256']
    rows = json.loads((WORK / 'rows.json').read_text()) + json.loads(Path('scratch/balanced_nine_20261111/rows.json').read_text())
    with np.load(WORK / 'features.npz', allow_pickle=False) as z: arrays = {k: z[k] for k in z.files}
    with np.load(WORK / 'images.npz', allow_pickle=False) as z: originals = np.concatenate([z['train'], z['development']])
    legacy = np.concatenate([arrays['train'], arrays['development']]); assets_check(); cv2.setNumThreads(2); encoder = Encoder()
    sources = json.loads((experiment.ROOT / 'licensed_expanded_sources.json').read_text())
    sources.update(json.loads((experiment.ROOT / 'minor_F_freeze.json').read_text())['sources'])
    sources['andyF'] = json.loads((experiment.ROOT / 'andy_F_freeze.json').read_text())['source']
    for s in json.loads((experiment.ROOT / 'yb_series_sources.json').read_text()): sources['ybF' if s['chord'] == 'F' else 'yb_' + s['chord']] = s
    dev_sources = json.loads(Path('results/balanced_nine_2026_11_11/admitted_sources.json').read_text())
    values = []; available = []; board_types = []; details = []; hashes = {}; cap = None; previous = None
    try:
        for i, r in enumerate(rows):
            if i >= 477: name = r['source']; video = Path('scratch/balanced_nine_20261111') / (name + '.mp4'); meta = dev_sources[name]
            else:
                name = r.get('source', r['corpus'])
                if r['group'] == 'andy_added_F': name = 'andyF'
                elif r['corpus'] == 'ybF': name = 'ybF' if r['chord'] == 'F' else 'yb_' + r['chord']
                video = PARENT / (name + '.mp4'); meta = sources[name]
                assert meta['license'] == 'Creative Commons Attribution license (reuse allowed)'
            if video != previous:
                if cap is not None: cap.release()
                assert sha256(video) == meta['video_sha256']; hashes[str(video)] = meta['video_sha256']; cap = cv2.VideoCapture(str(video)); previous = video
            cap.set(cv2.CAP_PROP_POS_MSEC, r['seconds'] * 1000); success, bgr = cap.read()
            if not success: raise ValueError('Native source decode failed')
            crop = crop_roi(bgr, r['roi'])[0]; np.testing.assert_array_equal(prepare_rgb(crop), originals[i])
            rgb = crop[..., ::-1].copy(); points = encoder.rtm.predict(rgb); kind = 0.; reference = None
            if points is None: hybrid = legacy[i].copy(); board = np.zeros(281, np.float32); ok = False
            else:
                hand, _ = align_hand(rgb, points); _, presence, _, world = encoder.net.predict(hand); hybrid, ok = combine(points, world, presence)
                board, board_ok, detail = board_relationships(rgb, points)
                if board_ok:
                    board, _ = refined_features(rgb, board, detail); kind = .5
                    profile = hand_fret_profile(rgb, points) or detail; reference = wire_bounds(rgb, points, profile)
                    if reference is not None:
                        try: board = update_features(board, points, reference); kind = 1.
                        except ValueError: reference = None
                details.append({'row': i, 'shape': list(rgb.shape), 'hand_points': points.tolist(), 'reference': reference})
            values.append(np.r_[legacy[i], hybrid, board, kind]); available.append(ok); board_types.append(kind)
            if i % 150 == 0: print('Native pose+board', i, '/612', flush=True)
    finally:
        if cap is not None: cap.release()
    values = np.stack(values); assert values.shape == (612, 1164) and np.isfinite(values).all()
    np.testing.assert_array_equal(values[:, :441], legacy)
    arrays['train'], arrays['development'] = values[:477], values[477:]
    np.savez_compressed(WORK / 'native_features.npz', **arrays); save(WORK / 'native_details.json', details)
    OUT.mkdir(exist_ok=True); save(OUT / 'inputs.json', {**audit, 'feature_sha256': sha256(WORK / 'native_features.npz'),
        'code_sha256': sha256(__file__), 'native_joint_available': [sum(available[:477]), sum(available[477:])],
        'board_reference_counts': {str(k): [board_types[:477].count(k), board_types[477:].count(k)] for k in (0., .5, 1.)},
        'native_source_hashes': hashes, 'all612_decoded_original_crops_match_frozen_pixels': True,
        'legacy_joint_block_unchanged': True, 'fallback': 'Original hand-missing masks/denominators retained; missing native pose uses original joint block; missing board uses zero block/type0',
        'board_type': '0missing, .5estimated grid,1wire-bound refinement; indicators are not probabilities',
        'limits': audit['limits'] + ' Native coordinates improve input detail but do not verify hidden fingertip contacts.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('action', choices=('prepare', 'train')); action = parser.parse_args().action
    if action == 'prepare': prepare()
    else:
        experiment.OUT = OUT
        experiment.train(featurefile=WORK / 'native_features.npz', descriptors=('hybrid', 'native_joints', 'native_board'))
