"""Check that the cross-variant choice uses validation only and shared pose weights."""
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def main():
    saved=json.loads((ROOT/'comparison_selection.json').read_text());records=saved['validation_records']
    assert set(records)=={'joint_contact_expanded_2026_11_09','joint_contact_field_2026_11_09'}
    for name,record in records.items():
        assert record==json.loads((ROOT.parent/name/'selection.json').read_text())['selected']
        assert record['preserves_every_correct_G_D']
    rank=lambda name:(records[name]['C_gain'],-records[name]['overrides'],records[name]['threshold'],-records[name]['epoch'],-records[name]['c_weight'],name==ROOT.name)
    assert saved['selected_variant']==max(records,key=rank)and saved['score_results_used']is False
    assert len({hashlib.sha256((ROOT.parent/name/'pose.pt').read_bytes()).hexdigest()for name in records})==1
    components=json.loads((ROOT/'component_comparison.json').read_text())['results']
    baselines=json.loads((ROOT/'component_baselines.json').read_text())
    for model,saved_sources in baselines.items():
        for source,v in saved_sources.items():
            measured=components[model]['sources'][source];tp,fp,fn=measured['contact_tp_fp_fn'];n=measured['contact_known'];positive=tp+fn;negative=n-positive;tn=negative-fp
            assert 0<=tn<=negative and v['known_labels']==n and v['positive_labels']==positive
            for key,expected in {'always_contact_f1':2*positive/(n+positive),'always_contact_accuracy':positive/n,'model_accuracy':(tp+tn)/n,'model_balanced_accuracy':.5*(tp/max(positive,1)+tn/max(negative,1)),'always_contact_balanced_accuracy':.5}.items():assert math.isclose(v[key],expected,abs_tol=1e-12)
            assert math.isclose(measured['contact_f1'],2*tp/max(2*tp+fp+fn,1),abs_tol=1e-12)
    print(json.dumps({'ok':True,'validation_selected_variant':saved['selected_variant'],'footage_scores_used_for_choice':False}))


if __name__=='__main__':main()
