"""Standard-library recount of aggregate weak-label metrics and guarded chord results."""
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
LABELS=('C','G','D','unknown')


def read(name):return json.loads((ROOT/name).read_text())


def recount(rows,saved,key):
    matrix=[[0]*4 for _ in range(4)]
    for r in rows:matrix[r['truth']][r[key]]+=1
    assert matrix==saved['confusion_matrix']
    for i,label in enumerate(LABELS):
        tp=matrix[i][i];total=sum(matrix[i]);called=sum(r[i]for r in matrix);v=saved['per_class'][label]
        assert (tp,total)==(v['correct'],v['total'])
        assert math.isclose(v['recall'],tp/max(total,1),abs_tol=1e-12)
        assert math.isclose(v['f1'],2*tp/max(total+called,1),abs_tol=1e-12)
    assert saved['target_correct']==sum(matrix[i][i]for i in range(3))
    assert saved['target_total']==sum(sum(r)for r in matrix[:3])


def decision(row,threshold):
    b=row['rgb_probabilities'];p=row['probabilities']
    assert len(b)==len(p)==3 and math.isclose(sum(b),1,abs_tol=1e-6)and math.isclose(sum(p),1,abs_tol=1e-6)
    baseline=max(range(3),key=lambda i:b[i]);best=max(range(3),key=lambda i:p[i]);use=bool(row['available']and baseline!=0 and best==0 and p[0]>=threshold)
    raw=best if row['available']and max(p)>=.4 else 3
    return baseline,raw,use,0 if use else baseline


def components():
    saved=read('monitor_metrics.json');selection=read('relationship_selection.json');history=read('relationship_history.json');m=saved['confusions'];assert len(m)==6 and all(len(x)==20 and all(len(row)==21 for row in x)for x in m)
    assert all(type(n)is int and n>=0 for x in m for row in x for n in row)
    total=sum(n for x in m for row in x for n in row);correct=sum(m[s][f][f]for s in range(6)for f in range(20));baseline=sum(sum(m[s][saved['baseline_frets'][s]])for s in range(6));error=sum(n*(20 if p==20 else abs(f-p))for x in m for f,row in enumerate(x)for p,n in enumerate(row));metric=saved['metrics']
    assert total==metric['known_string_targets']and correct==metric['correct_known_strings']
    for key,value in [('known_string_accuracy',correct/total),('most_common_fret_accuracy',baseline/total),('mean_fret_error_missing_as20',error/total)]:assert math.isclose(metric[key],value,abs_tol=1e-10)
    assert math.isclose(metric['validation_loss'],saved['weighted_loss_numerator']/saved['weighted_loss_denominator'],rel_tol=1e-6)
    candidates=[r for r in history if 'validation_loss'in r];chosen=min(candidates,key=lambda r:(r['validation_loss'],r['epoch']))
    assert chosen==metric and selection['selected_epoch']==chosen['epoch']and selection['validation']==metric
    assert hashlib.sha256((ROOT/'relationships.pt').read_bytes()).hexdigest()==selection['checkpoint_sha256']
    data=read('data_audit.json');assert not(set(data['source_families']['train'])&set(data['source_families']['valid']))
    assert all(len(x)==64 for ids in data['source_families'].values()for x in ids)
    assert saved['private_ledger_in_git']is False


def main():
    components();selection=read('selection.json');valid=read('validation_predictions.json');results=read('reused_results.json');ledgers=read('reused_predictions.json');holds=read('tutorial_hold_predictions.json')
    for path,digest in read('evaluation_freeze.json')['files'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    for mode,choice in selection['variants'].items():
        threshold=choice['selected']['threshold'];assert len(valid[mode])==58
        for row in valid[mode]:
            b,g,u,p=decision(row,threshold);assert (b,g,u,p)==(row['baseline'],row['pure'],row['rescue'],row['prediction'])
            assert not(row['truth']in(1,2)and b==row['truth']and p!=row['truth'])
        recount(valid[mode],choice['selected']['validation'],'prediction');recount(valid[mode],choice['raw_validation'],'pure');recount(valid[mode],selection['baseline_validation'],'baseline')
        eligible=[r for r in choice['candidates']if r['preserves_every_correct_G_D']]
        assert choice['selected']==max(eligible,key=lambda r:(r['C_gain'],-r['overrides'],r['threshold'],-r['epoch'],-r['c_weight']))
        gain=sum(r['truth']==0 and r['prediction']==0 for r in valid[mode])-sum(r['truth']==0 and r['baseline']==0 for r in valid[mode]);assert gain==choice['selected']['C_gain']
        assert hashlib.sha256((ROOT/(mode+'_head.npz')).read_bytes()).hexdigest()==choice['head_sha256']
        rows=ledgers[mode];result=results['variants'][mode];assert len(rows)==143 and len({r['frame_id']for r in rows})==143
        for row in rows:
            b,g,u,p=decision(row,threshold);assert (b,g,u,p)==(row['baseline'],row['pure'],row['rescue'],row['prediction'])
            expected=[1.,0.,0.]if u else row['rgb_probabilities'];assert row['combined_probabilities']==expected
            if b==0:assert p==0
        for split,part in result['partitions'].items():
            sub=[r for r in rows if r['split']==split];assert len(sub)==part['frames']and sum(r['available']for r in sub)==part['available']
            for key in ('baseline','pure','prediction'):recount(sub,part['frame'][key],key)
        assert len(holds[mode])==30
        for hold in holds[mode]:
            sub=[r for r in rows if r['hold_id']==hold['hold_id']];assert len(sub)==2
            for key,field in [('baseline','rgb_probabilities'),('prediction','combined_probabilities')]:
                p=[sum(r[field][i]for r in sub)/2 for i in range(3)];assert hold[key]==max(range(3),key=lambda i:p[i])
            p=[sum((r['probabilities']+[0]if r['available']else[0,0,0,1])[i]for r in sub)/2 for i in range(4)];assert hold['pure']==(max(range(4),key=lambda i:p[i])if max(p)>=.4 else 3)
        for key in ('baseline','pure','prediction'):recount(holds[mode],result['partitions']['external']['hold'][key],key)
        preserved=all(result['partitions'][s][unit]['prediction']['per_class'][c]['correct']>=result['partitions'][s][unit]['baseline']['per_class'][c]['correct']for s,unit in [('external','hold'),('secondary','frame'),('hf_test','frame')]for c in ('G','D'))
        primary=result['partitions']['external']['hold'];improved=primary['prediction']['per_class']['C']['correct']>primary['baseline']['per_class']['C']['correct']
        assert preserved==result['guard_passed']and improved==result['tutorial_C_improved']and result['candidate_passes_reused_regression']==bool(preserved and improved and gain>0)
        for split,unit,expected in [('external','hold',[1,9,10]),('secondary','frame',[0,11,14]),('hf_test','frame',[12,7,11])]:assert [result['partitions'][split][unit]['baseline']['per_class'][c]['correct']for c in LABELS[:3]]==expected
    assert results['default_changed']is False and results['primary_mode']=='relationships'
    print(json.dumps({'ok':True,'modes':list(selection['variants']),'reused_frames_each':143,'tutorial_holds_each':30,'source_annotations_redistributed':False,'default_changed':False}))


if __name__=='__main__':main()
