"""Predict C/G/D from a cropped fretting-hand image with the frozen hybrid model."""
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
import joint_world_experiment as world
import joint_graph_experiment as base
from supervised_model import ChordPredictor,prepare_rgb,sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('image',type=Path);parser.add_argument('--protected',action='store_true',help='Also run the frozen RGB reference and C-only correction');args=parser.parse_args()
    image=cv2.imread(str(args.image))
    if image is None or min(image.shape[:2])<16:parser.error('Image must be a readable cropped fretting-hand field, at least16 pixels per side')
    world.configure('hybrid');root=world.ROOT;freeze=json.loads((root/'evaluation_freeze.json').read_text())
    if any(sha256(p)!=h for p,h in freeze['files'].items()):raise ValueError('Frozen model or source changed')
    base.assets_check();cv2.setNumThreads(2);encoder=world.Encoder();state=world.load_state(root/'rbf3.npz');field=prepare_rgb(image);reference=None
    if args.protected:
        import torch
        torch.set_num_threads(4);reference=ChordPredictor(base.BASELINE)
    start=time.perf_counter();x,ok=encoder.features(field);p=base.predict(x[None],state,np.array([ok]));out={'image':str(args.image),'joint_available':ok,'raw_chord':base.LABELS[int(base.calls(p)[0])],'raw_uncalibrated_scores':p[0].tolist()}
    if reference is not None:
        _,_,rgb=reference.predict_bgr(field[...,::-1].copy());threshold=json.loads((root/'selection.json').read_text())['variants']['rbf3']['selected']['threshold'];combined,use=base.rescue(rgb[None],p,np.array([ok]),threshold);out.update(protected_chord=base.LABELS[int(combined.argmax(1)[0])],C_correction=bool(use[0]))
    out.update(single_call_compute_ms=(time.perf_counter()-start)*1000,scope='C/G/D hand-shape prototype on a supplied crop; uncalibrated scores, no physical contact/string/fret or live-camera verification. Startup excluded; one call is not a warmed-up benchmark.')
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
