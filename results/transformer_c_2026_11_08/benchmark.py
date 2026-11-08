"""Same-input batch1 CPU timing and cached-vs-runtime prediction verification."""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from supervised_model import ChordPredictor, sha256
from transformer_chords import ASSETS, BASELINE, TransformerPredictor
from transformer_experiment import originals


def main():
    if (HERE/'timing.json').exists():
        raise FileExistsError('Timing evidence already exists; choose a separate output run')
    torch.set_num_threads(4)
    rows, images, _ = originals(ROOT/'scratch/ta_feedback_20261108/chord_data','evaluation')
    expected = {}
    with (HERE/'score/predictions.csv').open() as stream:
        for r in csv.DictReader(stream):
            expected[r['method'],r['frame_id']] = r
    records, summary = [], {}
    order = np.random.default_rng(581).permutation(len(rows)).tolist()
    for name in ('current','transformer','blend'):
        start = time.perf_counter()
        model = ChordPredictor(BASELINE) if name=='current' else TransformerPredictor(HERE/'fit'/(name+'.npz'),ASSETS)
        model.predict_bgr(np.zeros((224,224,3),np.uint8))
        cold = time.perf_counter()-start
        durations, max_error = [], 0.
        for i in order:
            bgr=np.ascontiguousarray(images[i][...,::-1]);begin=time.perf_counter();result=model.predict_bgr(bgr);end=time.perf_counter()
            label,p = (result[0],result[2]) if name=='current' else result
            ref=expected[name,rows[i]['frame_id']];target=np.array([float(ref['p_'+c]) for c in ('C','G','D')])
            error=float(np.max(np.abs(target-p)));max_error=max(max_error,error)
            assert error<3e-5 and label==ref['prediction'],(name,rows[i]['frame_id'],error,label,ref['prediction'])
            ms=(end-begin)*1000;durations.append(ms)
            records.append({'method':name,'frame_id':rows[i]['frame_id'],'split':rows[i]['split'],'chord':rows[i]['chord'],
                'prediction':label,'preprocess_inference_ms':ms,'max_score_difference':error})
        summary[name]={'frames':len(rows),'median_ms':float(np.median(durations)),'p95_ms':float(np.percentile(durations,95)),
            'max_ms':max(durations),'load_and_first_warmup_seconds':cold,'max_probability_difference':max_error,'runtime_predictions_match':True}
        print(name,summary[name],flush=True)
        if hasattr(model,'close'):model.close()
        del model
    with (HERE/'timing_samples.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    report={'hardware':'Same local CPU, float32, four Torch threads, batch1; no GPU or concurrent fitting.',
        'input':'All 143 unchanged 224px fretting-view evaluation inputs; same seeded order for each method.',
        'scope':'Includes Pillow RGB preprocessing and inference; excludes video decoding, camera exposure and interpreter startup. Load/warm-up separately reported; no physical transition latency measured.',
        'score_csv_sha256':sha256(HERE/'score/predictions.csv'),'models':summary}
    (HERE/'timing.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
