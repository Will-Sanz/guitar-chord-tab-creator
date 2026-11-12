"""One fixed late-fusion diagnostic preserving the stronger image-model control."""
import json
from pathlib import Path
import numpy as np
import torch
from chord_context_repair import OUT,CACHE,ROOT
from nine_goal_train import network
from nine_chord_followup import probabilities,LABELS
from supervised_model import normalized,sha256
from balanced_nine import score
from train_basic_chords import save


def main():
    target=OUT/'strong_context_protocol.json'
    if target.exists():raise FileExistsError('Preserve first fixed probe')
    torch.set_num_threads(2)
    source=ROOT/'convnext_aligned'; checkpoint=source/'selected.pt'; cache=Path('scratch/nine_goal_20261111/aligned_inputs.npz')
    assert sha256(checkpoint)==json.loads((source/'freeze.json').read_text())['selected_sha256']
    assert sha256(cache)==json.loads((ROOT/'alignment.json').read_text())['cache_sha256']
    selected=json.loads((OUT/'selection.json').read_text())['selected']; prediction=OUT/(selected+'_development_predictions.json')
    save(target,{'weight_strong_RGB':.8,'weight_repaired_view_head':.2,'selection':'Fixed single diagnostic, no weight sweep. Strong baseline previously selected on this exposed development set; NOT a fresh test.',
        'RGB_checkpoint_sha256':sha256(checkpoint),'input_sha256':sha256(cache),'secondary_prediction_sha256':sha256(prediction),'code_sha256':sha256(__file__),
        'website_changed':False,'final_test_opened':False})
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True); assert tuple(payload['metadata']['labels'])==LABELS
    model=network();model.load_state_dict(payload['state_dict'],strict=True)
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');model.eval().to(device)
    with np.load(cache,allow_pickle=False) as z: images=z['images'][int(z['training_fields']):]
    p=probabilities(model,images,device)
    old=json.loads((source/'selected_validation.json').read_text()); expected=np.array([r['probabilities'] for r in old['predictions']['frames']])
    np.testing.assert_allclose(p,expected,atol=1e-5,rtol=1e-5)
    q=np.array([r['probabilities'] for r in json.loads(prediction.read_text())['frames']]);assert p.shape==q.shape==(135,10)
    assert np.isfinite(q).all();np.testing.assert_allclose(q.sum(1),1,atol=1e-6)
    rows=json.loads((CACHE/'rows.json').read_text())['development'];results={}
    for name,values in [('strong_RGB_control',p),('fixed_late_fusion',.8*p+.2*q)]:
        metric,ledger=score(rows,values);results[name]=metric;save(OUT/(name+'_development_predictions.json'),ledger)
    assert results['strong_RGB_control']['holds']['correct']==17
    save(OUT/'strong_context_comparison.json',{'results':results,'strong_control_reproduced':True,'website_changed':False,'final_test_opened':False})
    print({name:m['holds']['correct'] for name,m in results.items()},'/27',flush=True)


if __name__=='__main__':main()
