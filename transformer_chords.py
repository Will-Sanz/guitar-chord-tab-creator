"""Optional frozen DINOv2 encoder and trained chord head; no network at inference."""
import argparse
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

import numpy as np
from supervised_model import LABELS, ChordPredictor, normalized, prepare_rgb, sha256
from supervised_train import write_json
from ta_chords_experiment import probabilities

ROOT = Path(__file__).resolve().parent
REVISION = '7764ea0f912e53c92e82eb78a2a1631e92725fc8'
SOURCE_SHA = '04276715cddb29d45d05bff3a6fc132224dc27749b279ac98ad2ce4620e20d48'
WEIGHTS_SHA = 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
ASSETS = ROOT / 'scratch/transformer_c_20261108'
BASELINE = ROOT / 'results/ta_feedback_2026_11_08/selected_rgb.pt'
DOWNLOADS = {'dinov2_source.zip': ('https://codeload.github.com/facebookresearch/dinov2/zip/' + REVISION, SOURCE_SHA),
             'dinov2_vits14_pretrain.pth': ('https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth', WEIGHTS_SHA)}


def source_files(assets):
    assets = Path(assets)
    archive = assets / 'dinov2_source.zip'
    if sha256(archive) != SOURCE_SHA:
        raise ValueError('DINOv2 source archive identity differs')
    files = {}
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            destination = assets / 'source' / entry.filename
            if not destination.resolve().is_relative_to((assets / 'source').resolve()) or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('Unsafe source archive member')
            if entry.filename.endswith('.py'):
                import hashlib
                files[entry.filename] = hashlib.sha256(z.read(entry)).hexdigest()
    return files


def setup(assets):
    assets = Path(assets); assets.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in DOWNLOADS.items():
        path = assets / name
        if not path.exists():
            temp = path.with_suffix(path.suffix + '.part')
            with urllib.request.urlopen(url, timeout=60) as response, temp.open('wb') as stream:
                for block in iter(lambda: response.read(1024 * 1024), b''):
                    stream.write(block)
            if sha256(temp) != digest:
                raise ValueError('Official download hash differs: ' + name)
            temp.rename(path)
        if sha256(path) != digest:
            raise ValueError('Cached asset hash differs: ' + name)
    files = source_files(assets)
    if not (assets / 'source' / ('dinov2-' + REVISION)).exists():
        with zipfile.ZipFile(assets / 'dinov2_source.zip') as z:
            z.extractall(assets / 'source')
    verify_source(assets, files)
    write_json(assets / 'assets.json', {'revision': REVISION, 'source_sha256': SOURCE_SHA,
        'weights_sha256': WEIGHTS_SHA, 'python_files': files, 'downloads': DOWNLOADS,
        'attribution': 'Meta Platforms, Inc. DINOv2; official Apache-2.0 source and model. See cached LICENSE and MODEL_CARD.md.'})
    print('Verified official DINOv2 source and pretrained weights')


def verify_source(assets, files=None):
    assets = Path(assets); files = source_files(assets) if files is None else files
    actual = {str(p.relative_to(assets / 'source')) for p in (assets / 'source').rglob('*.py')}
    if actual != set(files):
        raise ValueError('Extracted Python source tree differs from pinned archive')
    for name, digest in files.items():
        path = assets / 'source' / name
        if path.is_symlink() or not path.resolve().is_relative_to((assets / 'source').resolve()) or sha256(path) != digest:
            raise ValueError('Extracted source differs from pinned archive: ' + name)
    return assets / 'source' / ('dinov2-' + REVISION)


def load_encoder(assets):
    import torch
    assets = Path(assets); source = verify_source(assets)
    if sha256(assets / 'dinov2_vits14_pretrain.pth') != WEIGHTS_SHA:
        raise ValueError('Pretrained encoder identity differs')
    if 'dinov2' in sys.modules and not Path(sys.modules['dinov2'].__file__).resolve().is_relative_to(source.resolve()):
        raise ValueError('Another DINOv2 source is already imported')
    sys.path.insert(0, str(source))
    from dinov2.hub.backbones import dinov2_vits14
    torch.set_num_threads(4)
    model = dinov2_vits14(pretrained=False)
    state = torch.load(assets / 'dinov2_vits14_pretrain.pth', map_location='cpu', weights_only=True)
    if not all(isinstance(v, torch.Tensor) and torch.isfinite(v).all() for v in state.values()):
        raise ValueError('Invalid encoder weights')
    model.load_state_dict(state, strict=True); model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def image_features(model, images):
    import torch
    with torch.inference_mode():
        values = model.forward_features(torch.from_numpy(normalized(images)))
        features = torch.cat((values['x_norm_clstoken'], values['x_norm_patchtokens'].mean(1)), 1).numpy()
    if features.shape != (len(images), 768) or not np.isfinite(features).all():
        raise ValueError('Invalid encoder outputs')
    return features


class TransformerPredictor:
    def __init__(self, checkpoint, assets=ASSETS):
        with np.load(checkpoint, allow_pickle=False) as a:
            self.state = {k: a[k] for k in ('mean', 'std', 'weight', 'bias')}
            self.metadata = json.loads(str(a['metadata']))
        meta = self.metadata
        if meta.get('architecture') != 'dinov2_vits14_frozen_head' or meta.get('labels') != list(LABELS) or meta.get('revision') != REVISION or meta.get('encoder_sha256') != WEIGHTS_SHA or meta.get('feature') not in ('cls', 'cls_mean') or meta.get('alpha') not in (.5, 1.):
            raise ValueError('Unsupported transformer checkpoint')
        width = 384 if meta['feature'] == 'cls' else 768
        if any(not np.isfinite(v).all() for v in self.state.values()) or self.state['mean'].shape != (width,) or self.state['std'].shape != (width,) or np.any(self.state['std'] <= 0) or self.state['weight'].shape != (3,width) or self.state['bias'].shape != (3,):
            raise ValueError('Invalid transformer head tensors')
        self.model = load_encoder(assets); self.baseline = None
        if meta['alpha'] < 1:
            if sha256(BASELINE) != meta['baseline_sha256']:
                raise ValueError('Blend reference model changed')
            self.baseline = ChordPredictor(BASELINE)

    def predict_rgb(self, rgb):
        x = image_features(self.model, rgb[None])
        if self.metadata['feature'] == 'cls':
            x = x[:, :384]
        p = probabilities(x, self.state)[0]
        if self.baseline is not None:
            import torch
            with torch.inference_mode():
                baseline = self.baseline.model(torch.from_numpy(normalized(rgb[None]))).softmax(1)[0].numpy()
            p = self.metadata['alpha'] * p + (1 - self.metadata['alpha']) * baseline
        return LABELS[int(p.argmax())], p

    def predict_bgr(self, bgr):
        return self.predict_rgb(prepare_rgb(bgr))

    def close(self):
        pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('setup'); p.add_argument('--assets', default=str(ASSETS))
    p = sub.add_parser('live'); source = p.add_mutually_exclusive_group(required=True); source.add_argument('--video'); source.add_argument('--camera', type=int)
    p.add_argument('--assets', default=str(ASSETS)); p.add_argument('--model', required=True); p.add_argument('--roi', nargs=4, type=float, default=(0,0,1,1)); p.add_argument('--seconds', type=float); p.add_argument('--output')
    args = parser.parse_args()
    if args.command == 'setup':
        setup(args.assets)
    else:
        from live_relationships import run
        args.backbone = args.pose = None
        run(args, predictor_factory=lambda checkpoint, backbone, pose: TransformerPredictor(checkpoint, args.assets))
