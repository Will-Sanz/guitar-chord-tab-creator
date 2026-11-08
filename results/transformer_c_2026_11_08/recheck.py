"""Independent standard-library recomputation of all metrics, selection and guards."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'ta_feedback_2026_11_08'
HELPERS=runpy.run_path(str(OLD/'recheck.py'),run_name='metric_helpers')
recalculate,compare=HELPERS['recalculate'],HELPERS['compare']


def read(name):return json.loads((HERE/name).read_text())


def main():
    manifest={r['frame_id']:r for r in json.loads((OLD/'chord_manifest.json').read_text()) if r['view']==0}
    with (HERE/'fit/cv_predictions.csv').open() as f:cv=list(csv.DictReader(f))
    groups=defaultdict(list)
    for row in cv:
        record=manifest[row['frame_id']]
        assert record['split']=='train' and record['corpus']=='tutorial' and record['instructor_id']==row['fold']
        row['available']='True'
        groups[row['feature'],int(row['c_weight']),int(row['epoch']),float(row['alpha'])].append(row)
    selection=read('fit/selection.json');candidates=[]
    for record in selection['candidates']:
        key=record['feature'],record['c_weight'],record['epoch'],record['alpha']
        actual=recalculate(groups[key],manifest);compare(actual,record['metrics'])
        matrix=actual['hold']['confusion_matrix']
        candidates.append((record,actual,[matrix[i][i] for i in range(3)]))
    with (OLD/'chord_fit/cv_predictions.csv').open() as f:
        baseline=[r for r in csv.DictReader(f) if r['variant']=='pooled_rgb' and int(r['epoch'])==20]
    for r in baseline:r['available']='True'
    actual_base=recalculate(baseline,manifest);compare(actual_base,selection['baseline_cv'])
    floor=[actual_base['hold']['confusion_matrix'][i][i] for i in range(3)]
    def pick(values):
        valid=[r for r in values if r[2][1]>=floor[1] and r[2][2]>=floor[2]]
        def rank(r):
            c,m,counts=r
            return counts[0],m['hold']['macro_f1'],-c['epoch'],-c['c_weight'],0 if c['feature']=='cls' else -1,c['alpha']
        return max(valid,key=rank) if valid else max(values,key=lambda r:(min(r[2]),*rank(r)))
    selected={}
    for name,alpha in [('transformer',1.),('blend',.5)]:
        winner=pick([r for r in candidates if r[0]['alpha']==alpha]);record=winner[0];selected[name]=winner
        assert all(record[k]==selection['chosen'][name][k] for k in ('feature','c_weight','epoch','alpha'))
    primary=pick(list(selected.values()))
    assert selection['primary']==('transformer' if primary[0]['alpha']==1. else 'blend')
    with (HERE/'score/predictions.csv').open() as f:scored=list(csv.DictReader(f))
    groups=defaultdict(list)
    for row in scored:
        assert manifest[row['frame_id']]['split']!='train';row['available']='True';groups[row['method'],row['split']].append(row)
    metrics=read('score/metrics.json');recomputed={}
    for method,splits in metrics.items():
        recomputed[method]={}
        for split,record in splits.items():
            actual=recalculate(groups[method,split],manifest);compare(actual,record);recomputed[method][split]=actual
    guards=read('score/guards.json');passed={}
    for method in ('transformer','blend'):
        all_ok=True
        for split,level in [('external','hold'),('secondary','frame'),('hf_test','frame')]:
            a=recomputed['current'][split][level]['confusion_matrix'];b=recomputed[method][split][level]['confusion_matrix']
            ok=b[1][1]>=a[1][1] and b[2][2]>=a[2][2] and (b[0][0]>=a[0][0] if split=='hf_test' else b[0][0]>a[0][0])
            assert bool(ok)==guards[method]['splits'][split]['passed'];all_ok &= ok
        assert bool(all_ok)==guards[method]['passed'];passed[method]=bool(all_ok)
    result={'status':'passed','candidate_configurations':len(candidates),'cv_prediction_rows':len(cv),'evaluation_prediction_rows':len(scored),
        'primary':selection['primary'],'recommendation_guard':passed,'metrics':recomputed}
    (HERE/'metric_recalculation.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Every CV/evaluation metric, selected configuration, primary and per-class guard independently agrees.')


if __name__=='__main__':main()
