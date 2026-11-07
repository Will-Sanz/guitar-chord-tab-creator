"""Optional MobileNetV2 chord model; legacy appearance models remain separate."""
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image

LABELS = ('C', 'G', 'D')
PREPROCESS = {'size': 224, 'resize': 'Pillow bilinear, fit, round, center pad',
              'padding_rgb': [124, 116, 104], 'mean': [.485, .456, .406],
              'std': [.229, .224, .225], 'color': 'RGB'}
ARCHITECTURE = 'torchvision.mobilenet_v2.linear_3'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare_rgb(bgr):
    """Preserve every crop pixel's field of view; same function at train/inference."""
    if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size:
        raise ValueError('Expected nonempty uint8 BGR crop')
    h, w = bgr.shape[:2]
    scale = 224 / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = np.asarray(Image.fromarray(bgr[..., ::-1]).resize((nw, nh), Image.Resampling.BILINEAR))
    canvas = np.full((224, 224, 3), PREPROCESS['padding_rgb'], dtype=np.uint8)
    left, top = (224 - nw) // 2, (224 - nh) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


def normalized(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[1:] != (224, 224, 3):
        raise ValueError('Expected uint8 RGB N×224×224×3')
    return ((rgb.astype(np.float32) / 255 - np.float32(PREPROCESS['mean'])) /
            np.float32(PREPROCESS['std'])).transpose(0, 3, 1, 2).copy()


def new_network():
    import torch
    from torchvision.models import mobilenet_v2
    model = mobilenet_v2(weights=None)
    model.classifier = torch.nn.Linear(model.last_channel, len(LABELS))
    return model


def load_checkpoint(path):
    import torch
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(payload, dict) or set(payload) != {'metadata', 'state_dict'}:
        raise ValueError('Invalid supervised checkpoint structure')
    meta = payload['metadata']
    if not isinstance(meta, dict) or meta.get('architecture') != ARCHITECTURE or meta.get('labels') != list(LABELS) or meta.get('preprocessing') != PREPROCESS:
        raise ValueError('Unsupported architecture, label order or preprocessing')
    if meta.get('stage') not in ('frozen', 'finetuned') or meta.get('input') not in ('hand', 'context'):
        raise ValueError('Invalid supervised model identity')
    state = payload['state_dict']
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) and torch.isfinite(v).all() for v in state.values()):
        raise ValueError('Nonfinite or invalid checkpoint tensors')
    model = new_network()
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, meta


class ChordPredictor:
    def __init__(self, path):
        import torch
        torch.set_num_threads(4)
        self.model, self.metadata = load_checkpoint(path)
        if self.metadata['input'] != 'hand':
            raise ValueError('Context-control checkpoints are not chord recognizers')
        self.labels = LABELS

    def predict_bgr(self, bgr):
        import torch
        with torch.inference_mode():
            logits = self.model(torch.from_numpy(normalized(prepare_rgb(bgr)[None])))
            probabilities = logits.softmax(1)[0].numpy()
        if not np.isfinite(probabilities).all():
            raise ValueError('Model produced nonfinite probabilities')
        index = int(probabilities.argmax())
        return LABELS[index], float(probabilities[index]), probabilities
