"""Reload checkpoints, reproduce all scored probabilities, check GPU parity."""
import json
import importlib.util
from pathlib import Path
import numpy as np
import torch
import finger_fret_named as markers
from finger_string_fret_experiment import OUT, BASE, DATA, PARENT, WORK, RefinedDetector, infer
from supervised_model import sha256
from ta_edge_experiment import predict
from balanced_nine import score
from train_basic_chords import save


def main():
    torch.set_num_threads(2)
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert sha256(BASE)==protocol['base_sha256']
    result=json.loads((OUT/'comparison.json').read_text()); selections=json.loads((OUT/'head_selection.json').read_text())
    rows=json.loads(Path('scratch/balanced_nine_20261111/rows.json').read_text())
    with np.load(WORK/'features.npz',allow_pickle=False) as z: joints=z['development']
    records={}
    for name,selection in selections.items():
        assert sha256(OUT/(name+'_features.npz'))==selection['features_sha256']
        assert sha256(OUT/(name+'_head.npz'))==selection['head_sha256']
        with np.load(OUT/(name+'_features.npz'),allow_pickle=False) as z: feature=z['feature'][477:]
        with np.load(OUT/(name+'_head.npz'),allow_pickle=False) as z: state={k:z[k] for k in z.files}
        x=np.c_[joints,feature] if selection['hybrid'] else feature
        p=np.c_[predict(x,state),np.zeros(135)]
        ledger=json.loads((OUT/(name+'_development_predictions.json')).read_text())
        expected=np.array([r['probabilities'] for r in ledger['frames']])
        np.testing.assert_allclose(p,expected,atol=1e-10,rtol=1e-10)
        metrics,_=score(rows,p); assert metrics==result['results'][name]
        records[name]={'recomputed_frames':135,'correct':metrics['holds']['correct'],'holds':27,'head_and_features_hash_checked':True}
    training=json.loads((OUT/'training_result.json').read_text())
    assert sha256(OUT/'detector.pt')==training['selected_checkpoint_sha256']
    payload=torch.load(OUT/'detector.pt',map_location='cpu',weights_only=True)
    assert all(torch.isfinite(v).all() for v in payload['state_dict'].values())
    model=RefinedDetector(); model.load_state_dict(payload['state_dict'],strict=True)
    images,points,valid,photo_rows,_=markers.load(DATA,PARENT)
    ids=[i for i,r in enumerate(photo_rows) if r['split']=='valid'][:4]
    cpu=infer(model,images[ids],torch.device('cpu'))
    parity={'checked':False,'reason':'No local GPU available'}
    if torch.backends.mps.is_available():
        gpu=infer(model.to('mps'),images[ids],torch.device('mps'))
        for a,b in zip(cpu,gpu): np.testing.assert_allclose(a,b,atol=1e-4,rtol=1e-4)
        parity={'checked':True,'frames':4,'map_max_error':float(np.abs(cpu[0]-gpu[0]).max()),'availability_max_error':float(np.abs(cpu[1]-gpu[1]).max())}
    spec=importlib.util.spec_from_file_location('existing_marker_diagnostics','results/finger_fret_named_2026_11_08/run.py')
    diagnostic=importlib.util.module_from_spec(spec); spec.loader.exec_module(diagnostic)
    vi=[i for i,r in enumerate(photo_rows) if r['split']=='valid']; localization={}
    base=markers.NamedPredictor(BASE); meta=json.loads((OUT/'baseline_localization.json').read_text())
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    for name,net,thresholds,distance in [('baseline',base.model,meta['thresholds'],meta['fret_distance']),
            ('refined',model,payload['thresholds'],payload['fret_distance'])]:
        maps,available=infer(net.to(device),images[vi],device)
        decoded=markers.decode(maps,available,thresholds,distance)
        localization[name]=diagnostic.diagnostics(decoded,points[vi],valid[vi])
    save(OUT/'localization_diagnostics.json',{'split':'Existing exposed58photo validation ONLY; no test photos','results':localization})
    save(OUT/'verification.json',{'models':records,'safe_checkpoint_reload':True,'checkpoint_hash_checked':True,'cpu_mps_parity':parity,
        'final_test_opened':False,'website_changed':False})
    print({name:r['correct'] for name,r in records.items()},'verified; parity',parity,flush=True)


if __name__=='__main__': main()
