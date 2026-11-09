"""Independent standard-library verification of the frozen C rescue comparison."""
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
LABELS=['C','G','D','unknown']


def read(name):return json.loads((ROOT/name).read_text())

def recount(rows,saved,key):
    matrix=[[0]*4 for _ in range(4)]
    for r in rows:matrix[r['truth']][r[key]]+=1
    assert matrix==saved['confusion_matrix']
    for i,label in enumerate(LABELS):
        tp=matrix[i][i];total=sum(matrix[i]);called=sum(r[i]for r in matrix)
        v=saved['per_class'][label]
        assert (tp,total)==(v['correct'],v['total'])
        assert math.isclose(v['recall'],tp/max(total,1),abs_tol=1e-12)
        assert math.isclose(v['f1'],2*tp/max(total+called,1),abs_tol=1e-12)
    assert saved['target_correct']==sum(matrix[i][i]for i in range(3))
    assert saved['target_total']==sum(sum(r)for r in matrix[:3])


def decision(row,threshold):
    b=row['rgb_probabilities'];p=row['probabilities']
    assert len(b)==len(p)==3 and math.isclose(sum(b),1,abs_tol=1e-6)and math.isclose(sum(p),1,abs_tol=1e-6)
    baseline=max(range(3),key=lambda i:b[i]);best=max(range(3),key=lambda i:p[i])
    rescue=bool(row['available']and baseline!=0 and best==0 and p[0]>=threshold)
    return baseline,rescue,0 if rescue else baseline


def main():
    selected=read('selection.json');threshold=selected['selected']['threshold']
    for file,digest in read('evaluation_freeze.json')['files'].items():assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest
    for file,key in [('pose.pt','pose_sha256'),('chord_head.npz','head_sha256')]:
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==selected[key]
    valid=read('validation_predictions.json');assert len(valid)==58
    for r in valid:
        b,u,p=decision(r,threshold);assert (b,u,p)==(r['baseline'],r['rescue'],r['prediction'])
        assert not(r['truth']in(1,2)and r['baseline']==r['truth']and p!=r['truth'])
    recount(valid,selected['selected']['validation'],'prediction')
    recount(valid,selected['baseline_validation'],'baseline')
    recount(valid,selected['pure_geometry_validation'],'pure')
    eligible=[r for r in selected['candidates']if r['preserves_every_correct_G_D']]
    assert selected['selected']==max(eligible,key=lambda r:(r['C_gain'],-r['overrides'],r['threshold'],-r['epoch'],-r['c_weight']))
    assert selected['selected']['C_gain']==sum(r['truth']==0 and r['prediction']==0 for r in valid)-sum(r['truth']==0 and r['baseline']==0 for r in valid)
    rows=read('reused_predictions.json');result=read('reused_results.json');assert len(rows)==143 and len({r['frame_id']for r in rows})==143
    for r in rows:
        b,u,p=decision(r,threshold);assert (b,u,p)==(r['baseline'],r['rescue'],r['prediction'])
        expected=[1.,0.,0.]if u else r['rgb_probabilities'];assert r['combined_probabilities']==expected
        if r['baseline']==0:assert r['prediction']==0
    for split,report in result['partitions'].items():
        sub=[r for r in rows if r['split']==split]
        assert len(sub)==report['frames'];assert sum(r['available']for r in sub)==report['available']
        for key in ('baseline','pure','prediction'):recount(sub,report['frame'][key],key)
    holds=read('tutorial_hold_predictions.json');assert len(holds)==30
    for hold in holds:
        sub=[r for r in rows if r['hold_id']==hold['hold_id']];assert len(sub)==2
        for key,field in [('baseline','rgb_probabilities'),('prediction','combined_probabilities')]:
            p=[sum(r[field][i]for r in sub)/2 for i in range(3)];assert hold[key]==max(range(3),key=lambda i:p[i])
        p=[sum((r['probabilities']+[0]if r['available']else[0,0,0,1])[i]for r in sub)/2 for i in range(4)]
        assert hold['pure']==(max(range(4),key=lambda i:p[i])if max(p)>=.4 else 3)
    for key in ('baseline','pure','prediction'):recount(holds,result['partitions']['external']['hold'][key],key)
    guard=all(result['partitions'][s][unit]['prediction']['per_class'][c]['correct']>=result['partitions'][s][unit]['baseline']['per_class'][c]['correct']for s,unit in [('external','hold'),('secondary','frame'),('hf_test','frame')]for c in ('G','D'))
    assert result['guard_passed']==guard
    primary=result['partitions']['external']['hold']
    gain=primary['prediction']['per_class']['C']['correct']>primary['baseline']['per_class']['C']['correct']
    assert result['tutorial_C_improved']==gain
    assert result['candidate_passes_reused_regression']==bool(guard and gain and selected['selected']['C_gain']>0)
    assert result['default_changed']is False
    for split,unit,expected in [('external','hold',[1,9,10]),('secondary','frame',[0,11,14]),('hf_test','frame',[12,7,11])]:
        assert [result['partitions'][split][unit]['baseline']['per_class'][c]['correct']for c in LABELS[:3]]==expected
    print(json.dumps({'ok':True,'validation_photos':58,'reused_frames':143,'tutorial_holds':30,'G_D_preservation':guard,'default_changed':result['default_changed']}))


if __name__=='__main__':main()
