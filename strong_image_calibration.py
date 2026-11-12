"""Single validation-equivalent0.5 threshold diagnostic; no threshold sweep."""
import json
import numpy as np
import torch
from strong_image_adapter import RESULT,adapter,infer
from strong_image_repair import CACHE,TARGETS,training_data,correct,detector_score
from supervised_model import sha256
from train_basic_chords import save
from balanced_nine import score


def main():
    if (RESULT/'tie_protocol.json').exists():raise FileExistsError('Preserve first calibration diagnostic')
    report=json.loads((RESULT/'comparison.json').read_text())
    assert sha256(RESULT/'model.pt')==report['checkpoint_sha256']
    save(RESULT/'tie_protocol.json',{'policy':'One fixed alternative: prefer standard0.5 when it has zero false positives and no fewer target detections than the original threshold on the SAME adaptation-validation holds. Otherwise retain original threshold. No27hold labels used for this choice.',
        'checkpoint_sha256':report['checkpoint_sha256'],'diagnostic_status':'Follow-up after17/27 pilot; exposed development, not independent confirmation','code_sha256':sha256(__file__)})
    torch.set_num_threads(2);rows,images,development,_,_=training_data()
    people=json.loads((RESULT/'protocol.json').read_text())['split']['calibration_people']
    ids=[i for i,r in enumerate(rows) if r['instructor_id'] in people]
    vr=[{**rows[i],'benchmark':'adapter_validation','hold_id':rows[i].get('hold_id',rows[i]['group'])} for i in ids]
    payload=torch.load(RESULT/'model.pt',map_location='cpu',weights_only=True);model=adapter();model.load_state_dict(payload['state_dict'],strict=True)
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');q=infer(model.to(device),images[ids],device)
    thresholds={};checks={}
    for c,target in enumerate(TARGETS):
        original=detector_score(vr,q[:,c],target,payload['thresholds'][target]);standard=detector_score(vr,q[:,c],target,.5)
        thresholds[target]=.5 if standard['false_positives']==0 and standard['true_positives']>=original['true_positives'] else payload['thresholds'][target]
        checks[target]={'original':original,'standard':standard,'chosen':thresholds[target]}
    save(RESULT/'tie_selection.json',checks)
    assert sha256(CACHE/'adapter_probabilities.npz')==report['probabilities_sha256']
    with np.load(CACHE/'adapter_probabilities.npz',allow_pickle=False) as z:q=z['q']
    with np.load(CACHE/'features.npz',allow_pickle=False) as z:base=z['base']
    p=correct(base,{target:q[:,c] for c,target in enumerate(TARGETS)},thresholds);metric,ledger=score(development,p)
    save(RESULT/'tie_development_predictions.json',ledger);save(RESULT/'tie_comparison.json',{'metrics':metric,'thresholds':thresholds,'website_changed':False,'final_test_opened':False})
    print('Validation-equivalent standard calibration',metric['holds']['correct'],'/27',flush=True)


if __name__=='__main__':main()
