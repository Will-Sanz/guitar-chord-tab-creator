"""Benchmark the MIT-licensed released visual CNN without executing publisher code."""
import json
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image
import torch
from scipy.optimize import linear_sum_assignment
from balanced_nine import score, selfcheck
from joint_graph_experiment import weights
from nine_chord_followup import LABELS
from nine_joint_specialists import ROOT, WORK, PARENT
from predict import crop_roi
from supervised_model import normalized, prepare_rgb, sha256
from train_basic_chords import save

OUT = ROOT / 'released_cnn_2026_11_12'
RESEARCH = WORK / 'research'
WEIGHTS_SHA = 'a5a37ff5f2969d3281020713318a51097e859defec563329a44396cae761a6e6'


class Model(torch.nn.Module):
    # Architecture: yigitkucuk/ChorDetector-CNN-V0.1, MIT; weights remain local.
    def __init__(self):
        super().__init__(); layers = []; previous = 3
        for channels in (32, 64, 128, 256, 512):
            layers += [torch.nn.Conv2d(previous, channels, 3, padding=1), torch.nn.BatchNorm2d(channels), torch.nn.ReLU(), torch.nn.MaxPool2d(2)]
            previous = channels
        self.conv_layers = torch.nn.Sequential(*layers)
        self.fc_layers = torch.nn.Sequential(torch.nn.Dropout(.5), torch.nn.Linear(512*7*7, 1024), torch.nn.ReLU(), torch.nn.Dropout(.5), torch.nn.Linear(1024, 11))

    def forward(self, x): return self.fc_layers(self.conv_layers(x).flatten(1))


def label_mapping(q, rows):
    if q.shape != (len(rows), 11) or not np.isfinite(q).all(): raise ValueError('Expected11finite pretrained outputs')
    w = weights(rows); cost = []
    for chord in LABELS[:-1]:
        ids = np.array([r['chord'] == chord for r in rows]); assert ids.any()
        cost.append(np.average(-np.log(q[ids].clip(1e-8)), axis=0, weights=w[ids]))
    labels, outputs = linear_sum_assignment(np.array(cost)); assert labels.tolist() == list(range(9))
    return outputs


def remap(q, mapping):
    assert len(mapping) == len(set(mapping)) == 9
    others = [i for i in range(11) if i not in mapping]
    return np.c_[q[:, mapping], q[:, others].sum(1)]


def original_inputs(rows, expected):
    audit = json.loads((ROOT / 'specialists_native_2026_11_12/inputs.json').read_text())
    paths = {Path(p).stem: Path(p) for p in audit['native_source_hashes']}; hashes = audit['native_source_hashes']
    images = []; previous = None; cap = None
    try:
        for i, r in enumerate(rows):
            if i >= 477: name = r['source']
            else:
                name = r.get('source', r['corpus'])
                if r['group'] == 'andy_added_F': name = 'andyF'
                elif r['corpus'] == 'ybF': name = 'ybF' if r['chord'] == 'F' else 'yb_' + r['chord']
            video = paths[name]
            if video != previous:
                if cap is not None: cap.release()
                assert sha256(video) == hashes[str(video)]; cap = cv2.VideoCapture(str(video)); previous = video
            cap.set(cv2.CAP_PROP_POS_MSEC, r['seconds']*1000); ok, bgr = cap.read()
            if not ok: raise ValueError('Original source frame unavailable')
            crop = crop_roi(bgr, r['roi'])[0]; np.testing.assert_array_equal(prepare_rgb(crop), expected[i])
            images.append(np.asarray(Image.fromarray(crop[..., ::-1]).resize((224, 224), Image.Resampling.BILINEAR)))
    finally:
        if cap is not None: cap.release()
    return np.stack(images)


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / 'declaration.json').exists(): raise FileExistsError('Preserve first released-model benchmark')
    selfcheck(); torch.set_num_threads(2); cv2.setNumThreads(2)
    checkpoint = RESEARCH / 'best_chord_cnn.pth'; assert sha256(checkpoint) == WEIGHTS_SHA
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert all(isinstance(v, torch.Tensor) and torch.isfinite(v).all() for v in state.values())
    model = Model().eval(); model.load_state_dict(state, strict=True); del state
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu'); model.to(device)
    rows = json.loads((WORK / 'rows.json').read_text()); validation = json.loads(Path('scratch/balanced_nine_20261111/rows.json').read_text())
    with np.load(WORK / 'images.npz', allow_pickle=False) as z: expected = np.concatenate([z['train'], z['development']])
    save(OUT / 'declaration.json', {'source': 'https://huggingface.co/yigitkucuk/ChorDetector-CNN-V0.1',
        'revision': 'b53a63c4d744d223be6e80add099f4c52f836cf6', 'license_reported': 'MIT', 'checkpoint_sha256': WEIGHTS_SHA,
        'code_sha256': sha256(__file__), 'preprocessing': 'Author Resize224bilinear, ToTensor, ImageNetmean/std on ORIGINAL diagram-free ROI RGB; no letterbox',
        'class_mapping': 'Publisher saves plain state_dict without label map. Fit one-to-one output assignment on licensed training holds; whole-known-creator OOF checks; never derive order from development labels.',
        'weights_frozen': True, 'input_fields': 612, 'calibration_fields': 477, 'development_holds': 27,
        'limits': 'Publisher training data/person split unspecified. This is development evaluation, not proof of new-performer independence or original class semantics.', 'final_test_opened': False})
    started = time.monotonic(); images = original_inputs(rows+validation, expected); probabilities = []
    with torch.inference_mode():
        for start in range(0, len(images), 8):
            x = torch.from_numpy(normalized(images[start:start+8])).to(device); probabilities.append(torch.softmax(model(x),1).cpu().numpy())
    q = np.concatenate(probabilities); assert q.shape == (612, 11) and np.isfinite(q).all()
    np.testing.assert_allclose(q.sum(1), 1, atol=1e-5)
    person = np.array([r['instructor_id'] for r in rows]); cp = np.zeros((477, 10)); mappings = {}
    for held in sorted(set(person)):
        ti = np.flatnonzero(person != held); vi = np.flatnonzero(person == held)
        mapping = label_mapping(q[ti], [rows[i] for i in ti]); cp[vi] = remap(q[vi], mapping); mappings[held] = mapping.tolist()
    cv, cv_ledger = score(rows, cp); mapping = label_mapping(q[:477], rows); p = remap(q[477:], mapping)
    metrics, ledger = score(validation, p); save(OUT / 'cv_predictions.json', cv_ledger); save(OUT / 'development_predictions.json', ledger)
    np.savez_compressed(OUT / 'outputs.npz', raw=q, mapping=mapping)
    save(OUT / 'results.json', {'cv': cv, 'development': metrics, 'learned_output_mapping': dict(zip(LABELS[:-1], mapping.tolist())),
        'fold_output_mappings': mappings, 'output_sha256': sha256(OUT / 'outputs.npz'), 'seconds': time.monotonic()-started,
        'source_weights_unchanged': sha256(checkpoint) == WEIGHTS_SHA, 'all612_original_crops_match_frozen_pixels': True, 'final_test_opened': False, 'website_changed': False})
    print('Released pretrainedCNN:OOF', cv['holds']['correct'], '/48;development', metrics['holds']['correct'], '/27', flush=True)


if __name__ == '__main__': main()
