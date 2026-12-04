"""Train a regularized linear head on fixed guitar-trained MobileNetV2 features in Colab."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch

import ten_chord_study as study


RIDGE = (0.01, 0.2, 2.0)
SCALES = (1., 2., 4., 8., 12., 16., 24., 32.)
HOLDOUT = {'UCg3Z08idemId6vMEODhA8Bg', 'UCeH_D2ygm8b1jm1lLbEbDzg', 'UCZviKjIaKxi-qDfyRpcD_2w',
           'UCLvXPtVg7oX9MgqtS8OQkTw', 'UCHXRI5tkKvRuHIEBIJujmvA', 'UCPaFLuppmN6jPfMVzOn85FA'}


def pixel_view(rgb, view):
    if view == 0:
        return rgb
    if view == 1:
        return np.ascontiguousarray(rgb[:, ::-1])
    # Changes in camera framing and exposure preserve the chord being played.
    angle, scale, shift = ((5, 1.12, 4) if view == 2 else (-5, .92, -4))
    matrix = cv2.getRotationMatrix2D((111.5, 111.5), angle, scale)
    matrix[:, 2] += (shift, -shift)
    image = cv2.warpAffine(rgb, matrix, (224, 224), borderValue=(124, 116, 104))
    return cv2.convertScaleAbs(image, alpha=.95 if view == 2 else 1.04, beta=4)


@torch.inference_mode()
def features(backbone, rows, views):
    batches = []
    for view in range(views):
        for start in range(0, len(rows), 48):
            images = []
            for row in rows[start:start+48]:
                bgr = cv2.imread(str(row['path']), cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape != (224, 224, 3):
                    raise ValueError(f"Unexpected prepared crop {row['file']}")
                images.append(pixel_view(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), view))
            embedding = backbone(study.prepare(images, 'cuda')).mean(dim=(2, 3))
            batches.append(embedding.cpu())
        print('Encoded view', view+1, 'of', views, 'for', len(rows), 'images', flush=True)
    return torch.cat(batches).cuda().double()


def probabilities(logits):
    return torch.softmax(logits, dim=1).float().cpu().numpy()


def run(primary, supplement, output, expected_supplement):
    import google.colab
    import os
    if not torch.cuda.is_available() or not (os.environ.get('COLAB_RELEASE_TAG') or Path('/var/colab').exists()):
        raise RuntimeError('Training requires a hosted Google Colab GPU.')
    primary, supplement, output = map(Path, (primary, supplement, output))
    output.mkdir(parents=True, exist_ok=True)
    anchor = primary/'website-backbone.pt'
    if study.digest(anchor) != '49d8476632c5544f9d6bd430b83706ce8a8effedc474a1475536106ee835d8fc':
        raise ValueError('Starting guitar weights changed')
    code_digest = study.digest(Path(__file__))
    base_rows = json.loads((primary/'rows.json').read_bytes())
    extra_rows = json.loads((supplement/'rows.json').read_bytes())
    for rows, folder in [(base_rows,primary), (extra_rows,supplement)]:
        for row in rows:
            name = Path(row['file'])
            if name.is_absolute() or '..' in name.parts or row['player'] in HOLDOUT:
                raise ValueError('Invalid or reserved training/development input')
            row['path'] = folder/name
    training = [r for r in base_rows if r['split'] == 'train'] + extra_rows
    development = [r for r in base_rows if r['split'] in ('validation','historical')]
    if {r['player'] for r in training} & {r['player'] for r in development}:
        raise ValueError('A known development player appears in training')
    if len({(r['player'], r['hold'], r['chord']) for r in development}) != 48:
        raise ValueError('Development cohort has changed')
    torch.manual_seed(581)
    _, teacher = study.initialize(anchor)
    backbone = teacher.features.cuda().eval()
    nviews = 4
    train_features = features(backbone, training, nviews)
    dev_features = features(backbone, development, 1)
    # Equal mass for each chord, player/source, and hold within that source.
    w = torch.from_numpy(np.tile(study.sample_weights(training)/nviews, nviews)).cuda()[:,None]
    target = torch.tensor([study.LABELS.index(r['chord']) for r in training],device='cuda').repeat(nviews)
    y = torch.nn.functional.one_hot(target,len(study.LABELS)).double()
    mu = (w * train_features).sum(0)
    sigma = (w * (train_features-mu).square()).sum(0).sqrt().clamp_min(.02)
    x = (train_features-mu)/sigma
    prior = (w*y).sum(0)
    covariance = x.T @ (w*x)
    cross = x.T @ (w*(y-prior))
    eye = torch.eye(x.shape[1],device='cuda',dtype=x.dtype)
    candidates, winner, winner_key = [], None, None
    for ridge in RIDGE:
        coef = torch.linalg.solve(covariance + ridge*eye, cross) / sigma[:,None]
        bias = prior-mu@coef
        dev_logits = dev_features@coef+bias
        # Select the probability scale by hold NLL before comparing regularizers.
        trial = [(study.measure(development, probabilities(dev_logits*s)),s) for s in SCALES]
        metric, scale = min(trial,key=lambda row:(row[0]['nll'],row[1]))
        key = study.ranking(metric)
        candidates.append({'ridge':ridge,'scale':scale,'development':metric})
        print('Ridge',ridge,'scale',scale,'development',metric['correct'],'of',metric['total'],flush=True)
        if winner_key is None or key>winner_key:
            winner_key, winner = key, candidates[-1]
            wa, ba = (coef.T*scale).float().contiguous().cpu().numpy(), (bias*scale).float().cpu().numpy()
    np.savez_compressed(output/'head.npz',weight=wa,bias=ba)
    # The exact stored head and original convolutional weights suffice to reload in any runtime.
    verify = dev_features.float()@torch.from_numpy(wa).cuda().T + torch.from_numpy(ba).cuda()
    checked = study.measure(development, probabilities(verify))
    if checked['holds'] != winner['development']['holds']:
        raise ValueError('Stored float32 head changed a development decision')
    record = {'method':'MobileNetV2 frozen guitar backbone, source-balanced ridge head',
              'provider':'Google Colab','accelerator':torch.cuda.get_device_name(0),'torch':str(torch.__version__),
              'code_sha256':code_digest,'primary_weights_sha256':study.digest(anchor),
              'supplement_sha256':expected_supplement,'head_sha256':study.digest(output/'head.npz'),
              'train_fields':len(training),'additional_fields':len(extra_rows),'training_views':nviews,
              'development_holds':48,'label_order':study.LABELS,'selected':winner,'trials':candidates,
              'confirmation_used_for_selection':False,'cutoff':.4}
    study.save_json(output/'training.json',record)
    return record
