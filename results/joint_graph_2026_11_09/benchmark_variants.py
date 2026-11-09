"""Time all frozen graph variants sequentially on the same ten recorded fields."""
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
import torch
from joint_graph_experiment import ROOT,DATA,BASELINE,VARIANTS,Encoder,load_state,predict,rescue
from supervised_model import ChordPredictor,sha256
from ta_chords_experiment import load_inputs


def main():
    output=ROOT/'latency_all_variants.json'
    if output.exists():raise FileExistsError('Preserve first all-variant timing')
    frozen=json.loads((ROOT/'evaluation_freeze.json').read_text())
    assert all(sha256(p)==h for p,h in frozen['files'].items())
    torch.set_num_threads(4);cv2.setNumThreads(2);encoder=Encoder();reference=ChordPredictor(BASELINE)
    ledger=json.loads((ROOT/'reused_predictions.json').read_text())['linear3'];rows,images,_=load_inputs(DATA,'evaluation');assert [r['frame_id']for r in rows]==[r['frame_id']for r in ledger]
    ids=[i for i,r in enumerate(ledger)if r['available']][:10];assert len(ids)==10;selection=json.loads((ROOT/'selection.json').read_text());out={}
    for variant in VARIANTS:
        state=load_state(ROOT/(variant+'.npz'));threshold=selection['variants'][variant]['selected']['threshold'];timings={}
        for mode in ('raw','combined'):
            times=[]
            for i in range(110):
                image=images[ids[i%10]];start=time.perf_counter();x,ok=encoder.features(image);p=predict(x[None],state,np.array([ok]))
                if mode=='combined':
                    _,_,b=reference.predict_bgr(image[...,::-1].copy());rescue(b[None],p,np.array([ok]),threshold)
                elapsed=(time.perf_counter()-start)*1000
                if i>=10:times.append(elapsed)
            timings[mode]={'median_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95))}
        out[variant]=timings
    assert all(sha256(p)==h for p,h in frozen['files'].items())
    output.write_text(json.dumps({'variants':out,'fields':10,'warmup':10,'iterations_per_variant_mode':100,'torch_threads':4,'opencv_threads':2,'ort_threads':2,'benchmark_code_sha256':sha256(__file__),'scope':'Raw includes hand detection,21joint estimation,graph and classifier; combined addsRGB+Crescue. No capture,setup,smoothing or actual chord-change response.'},indent=2)+'\n');print(json.dumps(out),flush=True)


if __name__=='__main__':main()
