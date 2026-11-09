"""Export the retained model without fitting; check Torch/ONNX on fixed and real inputs."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from eight_chord_neural import Predictor
from supervised_model import prepare_rgb, normalized, sha256
from upload_tabs import CHORDS

root = Path(__file__).resolve().parents[1]
assert Path.cwd() == root
torch.set_num_threads(4)
checkpoint = Path('results/eight_chord_teachers_2026_11_09/finetuned.pt')
predictor = Predictor(checkpoint)
output = Path('web/eight-chords-49d84766.onnx')
inputs = [np.zeros((1, 3, 224, 224), np.float32), np.random.default_rng(581).normal(size=(1, 3, 224, 224)).astype(np.float32)]
clip = cv2.VideoCapture('data/recorded_strums/clips/Em_strum3.mp4')
ok, frame = clip.read(); clip.release()
if ok:
    h, w = frame.shape[:2]
    inputs.append(normalized(prepare_rgb(frame[int(.2*h):int(.85*h), int(.45*w):int(.92*w)])[None]))
with torch.inference_mode():
    torch.onnx.export(predictor.model, torch.from_numpy(inputs[0]), str(output), input_names=['input'], output_names=['logits'], opset_version=17, dynamo=False)
onnx.checker.check_model(str(output))
session = ort.InferenceSession(str(output), providers=['CPUExecutionProvider'])
errors = []
for value in inputs:
    with torch.inference_mode():
        expected = predictor.model(torch.from_numpy(value)).numpy()
    actual = session.run(None, {'input': value})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
    assert actual.argmax() == expected.argmax()
    errors.append(float(np.abs(actual - expected).max()))
metadata = {'file': output.name, 'onnx_sha256': sha256(output), 'checkpoint_sha256': sha256(checkpoint), 'labels': [*CHORDS, 'unknown'], 'name': predictor.metadata['name'], 'model_iteration': 7, 'export_is_training_iteration': False, 'opset': 17, 'verification_inputs': len(inputs), 'maximum_logit_difference': max(errors)}
Path('web/model.json').write_text(json.dumps(metadata, indent=2) + '\n')
print(json.dumps(metadata, indent=2))
