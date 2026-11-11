"""Export and check the nine-chord route against saved NumPy decisions and ONNX."""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path('scratch/onnx_export_deps').resolve()))
import numpy as np
import onnx
import onnxruntime as ort
import torch
from nine_chord_model import NineChordModel, ROOT, LABELS
from supervised_model import normalized, sha256
from ta_edge_experiment import WORK, predict, f_route
from train_basic_chords import save

torch.set_num_threads(4)
model = NineChordModel(); started = time.perf_counter()
output = Path('web/nine-chords-f-route.onnx')
with torch.inference_mode():
    torch.onnx.export(model, torch.zeros(1, 3, 224, 224), str(output), input_names=['input'], output_names=['logits'],
                      dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=17, dynamo=False)
onnx.checker.check_model(str(output))
options = ort.SessionOptions(); options.intra_op_num_threads = 4
session = ort.InferenceSession(str(output), sess_options=options, providers=['CPUExecutionProvider'])
with np.load(WORK / 'features.npz', allow_pickle=False) as z:
    features, baseline = z['model7_features'], z['model7_probabilities']
with np.load(ROOT / 'nine/model7_features.npz', allow_pickle=False) as z:
    state = {k: z[k] for k in z.files}
expected, _ = f_route(baseline, predict(features, state), model.threshold)
expected_labels = expected.argmax(1); expected_labels[expected.max(1) < .4] = 9
with np.load(WORK / 'inputs.npz', allow_pickle=False) as z:
    images = z['images']
max_error = 0.; predicted = []; times = []
with torch.inference_mode():
    for s in range(0, len(images), 16):
        x = normalized(images[s:s + 16]); native = model(torch.from_numpy(x)).numpy()
        start = time.perf_counter(); actual = session.run(None, {'input': x})[0]; times.append((time.perf_counter() - start) * 1000 / len(x))
        np.testing.assert_allclose(actual, native, atol=1e-3, rtol=1e-3)
        max_error = max(max_error, float(np.abs(actual - native).max()))
        p = np.exp(actual - actual.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        label = p.argmax(1); label[p.max(1) < .4] = 9
        np.testing.assert_array_equal(label, expected_labels[s:s + 16]); predicted.extend(label.tolist())
        if s % 512 == 0:
            print('ONNX parity', s, '/', len(images), flush=True)
metadata = {'file': output.name, 'onnx_sha256': sha256(output), 'checkpoint_sha256': sha256(ROOT / 'nine/model7_features.npz'),
    'baseline_checkpoint_sha256': sha256('results/eight_chord_teachers_2026_11_09/finetuned.pt'), 'labels': LABELS,
    'name': 'Nine chords / retained MobileNetV2 + F route', 'profile': 'nine_f_route', 'export_is_training_iteration': False,
    'opset': 17, 'verification_inputs': len(images), 'maximum_logit_difference': max_error,
    'f_threshold': model.threshold, 'f_score_is_categorical_not_calibrated': True}
save(Path('web/model.json'), metadata)
save(ROOT / 'browser_export.json', {**metadata, 'seconds': time.perf_counter() - started, 'every_cached_decision_matches': True,
     'cpu_batched_per_frame_median_ms': float(np.median(times)), 'cpu_batched_per_frame_p95_ms': float(np.percentile(times, 95)),
     'timing_scope': 'Batched CPU ONNX inference only; no video decode, preprocessing or browser scheduling'})
print(json.dumps(metadata), flush=True)
