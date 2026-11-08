"""Export the selected RGB head into the existing predict.py checkpoint format."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from supervised_model import ARCHITECTURE, LABELS, PREPROCESS, load_checkpoint, normalized, sha256
from supervised_train import cpu_state, pretrained
from ta_chords_experiment import load_features, load_inputs, probabilities


def main():
    torch.set_num_threads(4)
    out = Path(__file__).resolve().parent
    selected = json.loads((out / 'chord_fit/selected.json').read_text())['variant']
    if not selected.endswith('rgb'):
        raise ValueError('Selected model needs the semantic streaming runner')
    target = out / 'selected_rgb.pt'
    if target.exists():
        raise FileExistsError(target)
    source = out / 'chord_fit' / (selected + '.npz')
    with np.load(source, allow_pickle=False) as a:
        state = {k: a[k] for k in ('weight', 'bias', 'mean', 'std')}
        meta = json.loads(str(a['metadata']))
    model = pretrained(out / 'rgb_backbone.pt')
    weight = state['weight'] / state['std'][None]
    bias = state['bias'] - weight @ state['mean']
    with torch.no_grad():
        model.classifier.weight.copy_(torch.from_numpy(weight))
        model.classifier.bias.copy_(torch.from_numpy(bias))
    metadata = {**meta, 'architecture': ARCHITECTURE, 'labels': list(LABELS), 'preprocessing': PREPROCESS,
                'stage': 'frozen', 'input': 'hand', 'exported_head_sha256': sha256(source)}
    torch.save({'metadata': metadata, 'state_dict': cpu_state(model)}, target)
    loaded, _ = load_checkpoint(target)
    data = ROOT / 'scratch/ta_feedback_20261108/chord_data'
    rows, features, _ = load_features(data, 'evaluation'); _, images, _ = load_inputs(data, 'evaluation')
    expected = probabilities(features['rgb'], state)
    with torch.inference_mode():
        actual = np.concatenate([loaded(torch.from_numpy(normalized(images[s:s+16]))).softmax(1).numpy() for s in range(0,len(images),16)])
    error = float(np.abs(expected - actual).max())
    assert error < 2e-5 and np.array_equal(expected.argmax(1), actual.argmax(1))
    (out / 'export_consistency.json').write_text(json.dumps({'status':'passed','frames':len(rows),
        'max_probability_error':error,'identical_argmax_predictions':len(rows),'checkpoint_sha256':sha256(target)},indent=2)+'\n')
    print('Exported and verified:', target, 'max score error', error)


if __name__ == '__main__': main()
