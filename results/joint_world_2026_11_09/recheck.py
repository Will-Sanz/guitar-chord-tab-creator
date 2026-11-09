"""Independent standard-library recount of joint-graph selection and comparisons."""
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
LABELS=('C','G','D','unknown')
def read(name):return json.loads((ROOT/name).read_text())
def argmax(p):return max(range(len(p)),key=lambda i:p[i])
def raw(p):return argmax(p)if max(p)>=.4 else 3


def check_metric(saved,rows=None,key=None):
    matrix=saved['confusion_matrix']
    if rows is not None:
        actual=[[0]*4 for _ in range(4)]
        for r in rows:actual[r['truth']][r[key]]+=1
        assert actual==matrix
    assert len(matrix)==4 and all(len(r)==4 for r in matrix)
    for i,c in enumerate(LABELS):
        tp=matrix[i][i];total=sum(matrix[i]);called=sum(r[i]for r in matrix);p=saved['per_class'][c]
        assert (p['correct'],p['total'])==(tp,total)
        assert math.isclose(p['recall'],tp/max(total,1),abs_tol=1e-12)
        assert math.isclose(p['f1'],2*tp/max(total+called,1),abs_tol=1e-12)
    assert saved['target_correct']==sum(matrix[i][i]for i in range(3))
    assert saved['target_total']==sum(sum(r)for r in matrix[:3])
    assert math.isclose(saved['target_macro_f1'],sum(saved['per_class'][c]['f1']for c in LABELS[:3])/3,abs_tol=1e-12)


def selected():
    s=read('selection.json');valid=read('validation_predictions.json');assert s['primary']=='world_rbf3_control'and s['new_143_scores_inspected']is False
    for kind,v in s['variants'].items():
        for c in v['cv_candidates']:
            check_metric(c['cv']);assert c['G_D_cv_guard']==(c['cv']['per_class']['G']['correct']>=9 and c['cv']['per_class']['D']['correct']>=13)
        pool=[c for c in v['cv_candidates']if c['G_D_cv_guard']];assert bool(pool)==v['cv_has_eligible_candidate'];assert v['selected_cv']==max(pool or v['cv_candidates'],key=lambda c:(c['cv']['per_class']['C']['correct'],c['cv']['target_macro_f1'],c['regularization'],-c['gamma']))
        assert hashlib.sha256((ROOT/(kind+'.npz')).read_bytes()).hexdigest()==v['model_sha256']
        eligible=[c for c in v['threshold_candidates']if c['preserves_every_correct_G_D']];choice=max(eligible,key=lambda r:(r['C_gain'],-r['overrides'],r['threshold']))
        if choice['C_gain']==0:choice=next(r for r in eligible if r['threshold']==1.01)
        assert choice==v['selected'];rows=[]
        for r in valid[kind]:
            b=r['baseline_probabilities'];p=r['probabilities'];use=r['available']and argmax(b)!=0 and argmax(p)==0 and p[0]>=choice['threshold'];combined=[1,0,0]if use else b
            assert use==r['rescue']and combined==r['combined_probabilities'];assert not(r['truth']in(1,2)and argmax(b)==r['truth']and argmax(combined)!=r['truth'])
            rows.append({'truth':r['truth'],'prediction':argmax(combined),'raw':raw(p)})
        assert len(rows)==58;check_metric(choice['validation'],rows,'prediction');check_metric(v['raw_validation'],rows,'raw')
    return s


def main():
    s=selected();results=read('reused_results.json');allrows=read('reused_predictions.json');allholds=read('tutorial_hold_predictions.json')
    for path,digest in read('evaluation_freeze.json')['files'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    for kind,v in results['variants'].items():
        threshold=s['variants'][kind]['selected']['threshold'];rows=allrows[kind];assert len(rows)==143 and len({r['frame_id']for r in rows})==143
        for r in rows:
            p=r['raw_probabilities'];b=r['rgb_probabilities'];use=r['available']and argmax(b)!=0 and argmax(p)==0 and p[0]>=threshold
            assert len(p)==4 and math.isclose(sum(p),1,abs_tol=1e-6)and all(x>=0 for x in p)
            assert (r['baseline'],r['raw'],r['prediction'],r['rescue'])==(argmax(b),raw(p),0 if use else argmax(b),use)
            assert r['combined_probabilities']==([1,0,0]if use else b)
            if not r['available']:assert p==[0,0,0,1]
        for split,part in v['partitions'].items():
            sub=[r for r in rows if r['split']==split];assert len(sub)==part['frames']and sum(r['available']for r in sub)==part['available']
            for key in ('baseline','raw','prediction'):check_metric(part['frame'][key],sub,key)
        holds=allholds[kind];assert len(holds)==30
        for h in holds:
            sub=[r for r in rows if r['hold_id']==h['hold_id']];assert len(sub)==2
            for key,field in [('baseline','rgb_probabilities'),('raw','raw_probabilities'),('prediction','combined_probabilities')]:
                p=[sum(r[field][i]for r in sub)/2 for i in range(len(sub[0][field]))];assert h[key]==(raw(p)if key=='raw'else argmax(p))
        for key in ('baseline','raw','prediction'):check_metric(v['partitions']['external']['hold'][key],holds,key)
        for key,flag in [('raw','raw_G_D_preserved'),('prediction','combined_G_D_preserved')]:
            preserved=all(v['partitions'][split][unit][key]['per_class'][c]['correct']>=v['partitions'][split][unit]['baseline']['per_class'][c]['correct']for split,unit in [('external','hold'),('secondary','frame'),('hf_test','frame')]for c in ('G','D'));assert preserved==v[flag]
        improved=v['partitions']['external']['hold']['prediction']['per_class']['C']['correct']>1;assert improved==v['combined_tutorial_C_improved'];assert v['candidate_passes_combined_gate']==bool(improved and v['combined_G_D_preserved']and s['variants'][kind]['selected']['C_gain']>0)
        for split,unit,expected in [('external','hold',[1,9,10]),('secondary','frame',[0,11,14]),('hf_test','frame',[12,7,11])]:assert [v['partitions'][split][unit]['baseline']['per_class'][c]['correct']for c in LABELS[:3]]==expected
    assert results['primary']=='world_rbf3_control'and results['default_changed']is False
    print(json.dumps({'ok':True,'variants':list(results['variants']),'reused_frames_each':143,'tutorial_holds_each':30,'default_changed':False}))


if __name__=='__main__':main()
