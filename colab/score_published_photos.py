"""Compare the two finished Colab fits on the published five-chord photographic test."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from colab.score_frozen_test import onnx_logits
from colab.ten_chord_study import LABELS, network
from supervised_model import normalized, prepare_rgb, sha256

FIVE=('C','D','Em','F','G')


def compare(logits, labels, truths):
    allowed=[labels.index(c) for c in FIVE]
    probs=np.exp(logits-logits.max(axis=1,keepdims=True)); probs/=probs.sum(axis=1,keepdims=True)
    full=[labels[i] if p>=.4 else 'unknown' for i,p in zip(probs.argmax(1),probs.max(1))]
    forced=[FIVE[i] for i in logits[:,allowed].argmax(1)]
    return {key:{'correct':sum(a==b for a,b in zip(calls,truths)),'total':len(truths)}
            for key,calls in [('native_vocabulary',full),('five_class_forced_choice',forced)]}


def main(archive, trained_dir):
    registry=ROOT/'results/award_training_2026_12_03'
    expected=json.loads((registry/'inputs.json').read_text())['public_training_archive_sha256']
    if sha256(archive)!=expected: raise ValueError('Unexpected published archive')
    fields=[];truths=[]
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            path=Path(name)
            if len(path.parts)!=4 or path.parts[0]!='test_data' or path.suffix.lower() not in ('.jpg','.jpeg','.png'):
                continue
            rgb=np.asarray(Image.open(io.BytesIO(z.read(name))).convert('RGB'))
            fields.append(prepare_rgb(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)));truths.append(path.parts[2])
    if len(fields)!=218 or set(truths)!=set(FIVE): raise ValueError('Incomplete published five-class test')
    images=np.stack(fields);torch.set_num_threads(2)
    web=json.loads((ROOT/'web/model.json').read_text())
    models={'website':compare(onnx_logits(ROOT/'web'/web['file'],images),web['labels'],truths)}
    for name in ('guitar-warm-start','published-fretboards'):
        weights=trained_dir/(name+'.pt');fit=json.loads((registry/(name+'.json')).read_text())
        if sha256(weights)!=fit['weights_sha256']: raise ValueError('A Colab checkpoint changed')
        model=network().eval(); model.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
        with torch.inference_mode():
            logits=np.concatenate([model(torch.from_numpy(normalized(images[i:i+16]))).numpy() for i in range(0,len(images),16)])
        models[name]=compare(logits,LABELS,truths)
    record={'source':'https://www.kaggle.com/datasets/jasraj312/guitar-chords-fretboard-crop-dataset-5-classes',
            'study':'https://hackmd.io/1B1YNwtLSUOeyzHfWY8yQw','archive_sha256':expected,
            'image_counts':dict(Counter(truths)),'models':models,'used_for_selection':False,
            'scope':'Each labeled photograph has one vote. The five-class calculation restricts outputs to the same five options. Project training includes some of these teachers in other recordings; this is an external collection comparison, not a new-player test.'}
    (registry/'published_photo_comparison.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(models))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('archive',type=Path);ap.add_argument('trained_dir',type=Path)
    args=ap.parse_args();main(args.archive,args.trained_dir)
