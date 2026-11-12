"""Cold-reload all view kernels and retain the prior pipeline diagnosis."""
import json
from pathlib import Path
import numpy as np
from chord_context_repair import OUT,CACHE,POSE,view_kernel,probabilities,standardized
from joint_graph_experiment import distance
from ta_edge_experiment import predict
from balanced_nine import score
from nine_chord_followup import LABELS
from nine_joint_specialists import WORK
from supervised_model import sha256
from train_basic_chords import save


def main():
    audit=json.loads((OUT/'inputs.json').read_text()); assert sha256(CACHE/'features.npz')==audit['feature_sha256']
    assert sha256(CACHE/'rows.json')==audit['rows_sha256']
    rows=json.loads((CACHE/'rows.json').read_text()); n=len(rows['train']); validation=rows['development']
    results=json.loads((OUT/'comparison.json').read_text()); hashes=json.loads((OUT/'model_hashes.json').read_text())
    with np.load(CACHE/'features.npz',allow_pickle=False) as z:rgb=z['rgb'][n:];geo=z['geometry'][n:]
    records={}
    for name,expected_hash in hashes.items():
        assert sha256(OUT/(name+'.npz'))==expected_hash
        with np.load(OUT/(name+'.npz'),allow_pickle=False) as z:state={k:z[k] for k in z.files}
        r=((rgb-state['rgb_mean'])/state['rgb_std']).clip(-12,12);g=((geo-state['geo_mean'])/state['geo_std']).clip(-12,12)
        p=probabilities(view_kernel(distance(r,state['rgb_centers']),distance(g,state['geo_centers']),float(state['alpha'])),state)
        ledger=json.loads((OUT/(name+'_development_predictions.json')).read_text())
        np.testing.assert_allclose(p,np.array([r['probabilities'] for r in ledger['frames']]),atol=1e-10,rtol=1e-10)
        metrics,_=score(validation,p); assert metrics==results['results'][name]
        records[name]={'correct':metrics['holds']['correct'],'total':27,'recomputed_frames':135,'hash_checked':True,'safe_array_loading':True}
    with np.load(WORK/'features.npz',allow_pickle=False) as z:joints=np.r_[z['train'],z['development']]
    selection=json.loads((POSE/'head_selection.json').read_text())['freihand']
    assert sha256(POSE/'freihand_features.npz')==selection['features_sha256'] and sha256(POSE/'freihand_head.npz')==selection['head_sha256']
    with np.load(POSE/'freihand_features.npz',allow_pickle=False) as z:f=z['feature']
    with np.load(POSE/'freihand_head.npz',allow_pickle=False) as z:s={k:z[k] for k in z.files}
    p=np.c_[predict(np.c_[joints,f],s),np.zeros(612)]
    prior_rows=json.loads((WORK/'rows.json').read_text()); diagnosis={}
    for split,rs,q in [('training',prior_rows,p[:477]),('development',validation,p[477:])]:
        metric,ledger=score(rs,q)
        diagnosis[split]={'correct_with_cutoff':metric['holds']['correct'],'total_holds':len(ledger['holds']),
            'raw_argmax_correct':sum(LABELS[int(np.argmax(r['probabilities']))]==r['truth'] for r in ledger['holds']),
            'below_cutoff':sum(max(r['probabilities'])<.4 for r in ledger['holds'])}
    diagnosis.update({'old_head_inputs':'441 normalized generic-joint features plus62 marker-coordinate/confidence features; NO RGB values or learned image features.',
        'nominal_marker_share_of_concatenated_distance':62/503,'interpretation':'Photo localization gain is not proof of video localization gain. Training48/48 versus weak held-creator/development results demonstrates poor generalization; omitted visual evidence and restricted477field head training are tested separately by broad geometry/RGB controls.'})
    strong={}
    if (OUT/'strong_context_comparison.json').exists():
        selected=results['selected']
        read=lambda name:np.array([r['probabilities'] for r in json.loads((OUT/(name+'_development_predictions.json')).read_text())['frames']])
        primary,secondary,blended=read('strong_RGB_control'),read(selected),read('fixed_late_fusion')
        # Reproduce the original float32 image-model multiplication before fusion.
        np.testing.assert_allclose(.8*primary.astype(np.float32)+.2*secondary,blended,atol=1e-10,rtol=1e-10)
        assert score(validation,primary)[0]['holds']['correct']==17
        assert score(validation,blended)[0]['holds']['correct']==16
        strong={'strong_control_correct':17,'fixed_blend_correct':16,'recomputed_blend_frames':135}
    save(OUT/'diagnosis.json',diagnosis);save(OUT/'verification.json',{'models':records,'strong_context':strong,'prior_head_hash_checked':True,'all135frame_probabilities_recomputed':True,'website_changed':False,'final_test_opened':False})
    print(records,flush=True)


if __name__=='__main__':main()
