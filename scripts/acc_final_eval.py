"""Score the deployed website model and frozen candidates on dev27 and the fresh test.

Usage: python scripts/acc_final_eval.py OUT.json NAME=MODEL.onnx [NAME=MODEL.onnx ...]
Every model runs through ONNX Runtime on identical preprocessed holds. The
deployed website ONNX (web/nine-chords-f-route.onnx) is always included.
"""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
from accuracy_eval import load_holds, score
from accuracy_train import to_tensor

LABELS = ('G', 'C', 'D', 'A', 'E', 'Em', 'Am', 'Dm', 'F', 'unknown')
SPEC = Path('results/accuracy_2026_11_19/test_spec.json')
FROZEN_SPEC_SHA = '5a97923af362dec9a72e58c9c64da9ec8eff135489cbad2ddffc5976ef0dc529'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def probs(path, images):
    s = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    out = []
    for i in range(0, len(images), 32):
        z = s.run(None, {'input': to_tensor(list(images[i:i + 32])).numpy()})[0]
        z = np.exp(z - z.max(1, keepdims=True)); out.append(z / z.sum(1, keepdims=True))
    return np.concatenate(out)


def main():
    assert sha(SPEC) == FROZEN_SPEC_SHA, 'test spec changed after freezing'
    models = {'website': 'web/nine-chords-f-route.onnx'}
    models.update(dict(a.split('=', 1) for a in sys.argv[2:]))
    dev_rows = json.loads(Path('scratch/dev27_rows.json').read_text())
    with np.load('scratch/dev27.npz') as z:
        dev_images = z['images']
    test_rows, test_images = load_holds(SPEC, 'scratch/acc19/videos')
    result = {'test_spec_sha256': FROZEN_SPEC_SHA, 'models': {}}
    for name, path in models.items():
        entry = {'onnx': path, 'onnx_sha256': sha(path)}
        for split, rows, images in [('dev27', dev_rows, dev_images), ('fresh_test', test_rows, test_images)]:
            entry[split] = score(rows, probs(path, images), LABELS)
            print(name, split, entry[split]['correct'], '/', entry[split]['total'], entry[split]['per_source'], flush=True)
        result['models'][name] = entry
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
