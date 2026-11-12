"""Verify the transfer comparison and retained photo-localization diagnostics."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch
import finger_fret_named as markers
from freihand_pretrain import OUT, FH, WORK, DATA, PARENT, load_model, infer
from supervised_model import sha256
from ta_edge_experiment import predict
from balanced_nine import score
from train_basic_chords import save


def main():
    torch.set_num_threads(2)
    selection=json.loads((OUT/'head_selection.json').read_text()); training=json.loads((OUT/'training_result.json').read_text())
    comparison=json.loads((OUT/'comparison.json').read_text()); rows=json.loads(Path('scratch/balanced_nine_20261111/rows.json').read_text())
    with np.load(WORK/'features.npz',allow_pickle=False) as z:joints=z['development']
    with np.load(FH/'inputs.npz',allow_pickle=False) as z:check_images=z['images'][:4]
    photos,points,valid,photo_rows,_=markers.load(DATA,PARENT); vi=[i for i,r in enumerate(photo_rows) if r['split']=='valid']
    spec=importlib.util.spec_from_file_location('existing_marker_diagnostics','results/finger_fret_named_2026_11_08/run.py')
    diagnostic=importlib.util.module_from_spec(spec); spec.loader.exec_module(diagnostic)
    verification={}; localization={}; device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    for name,s in selection.items():
        assert sha256(OUT/(name+'_features.npz'))==s['features_sha256'] and sha256(OUT/(name+'_head.npz'))==s['head_sha256']
        with np.load(OUT/(name+'_features.npz'),allow_pickle=False) as z:feature=z['feature'][477:]
        with np.load(OUT/(name+'_head.npz'),allow_pickle=False) as z:state={k:z[k] for k in z.files}
        x=np.c_[joints,feature] if s['hybrid'] else feature; p=np.c_[predict(x,state),np.zeros(135)]
        ledger=json.loads((OUT/(name+'_development_predictions.json')).read_text())
        np.testing.assert_allclose(p,np.array([r['probabilities'] for r in ledger['frames']]),atol=1e-10,rtol=1e-10)
        metrics,_=score(rows,p); assert metrics==comparison['results'][name]
        assert sha256(OUT/(name+'_detector.pt'))==training['checkpoint_hashes'][name]
        model,payload=load_model(OUT/(name+'_detector.pt')); cpu=infer(model,check_images,torch.device('cpu'))
        parity={'checked':False}
        if device.type=='mps':
            gpu=infer(model.to(device),check_images,device)
            for a,b in zip(cpu,gpu):np.testing.assert_allclose(a,b,atol=1e-4,rtol=1e-4)
            parity={'checked':True,'frames':4,'map_max_error':float(np.abs(cpu[0]-gpu[0]).max()),'availability_max_error':float(np.abs(cpu[1]-gpu[1]).max())}
        maps,availability=infer(model.to(device),photos[vi],device)
        localization[name]=diagnostic.diagnostics(markers.decode(maps,availability,payload['thresholds'],payload['fret_distance']),points[vi],valid[vi])
        verification[name]={'recomputed_frames':135,'holds':27,'correct':metrics['holds']['correct'],'safe_checkpoint_reload':True,'all_hashes_checked':True,'cpu_mps_parity':parity}
    save(OUT/'localization_diagnostics.json',{'split':'Existing exposed58photo validation only; no official test fields','results':localization})
    save(OUT/'verification.json',{'models':verification,'website_changed':False,'final_test_opened':False})
    print({name:r['correct'] for name,r in verification.items()},'verified',flush=True)


if __name__=='__main__':main()
