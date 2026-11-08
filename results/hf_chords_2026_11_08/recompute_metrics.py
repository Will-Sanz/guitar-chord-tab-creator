"""Recalculate saved predictions without importing either project scoring function."""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).parent
LABELS=('C','G','D')

def argmax(values):
    return max(range(3),key=lambda i:(values[i],-i))

def calculate(rows,group=False):
    cells=defaultdict(list)
    for i,r in enumerate(rows):cells[r['hold_id'] if group else str(i)].append(r)
    matrix=[[0]*4 for _ in range(3)]
    for group_rows in cells.values():
        assert len({r['chord'] for r in group_rows})==1
        p=[sum(float(r['p_'+c]) for r in group_rows)/len(group_rows) for c in LABELS]
        matrix[LABELS.index(group_rows[0]['chord'])][argmax(p)]+=1
    n=sum(map(sum,matrix));f1=[]
    for i in range(3):
        denominator=sum(matrix[i])+sum(r[i] for r in matrix)
        f1.append(2*matrix[i][i]/denominator if denominator else 0)
    return {'n':n,'accuracy':sum(matrix[i][i] for i in range(3))/n,'macro_f1':sum(f1)/3,'confusion_matrix':matrix}

def check(actual,expected):
    assert actual['n']==expected['n'] and actual['confusion_matrix']==expected['confusion_matrix']
    for key in ('accuracy','macro_f1'):assert abs(actual[key]-expected[key])<1e-12,(key,actual,expected)

report={}
for name in ('dataset','external','secondary'):
    directory=ROOT/(name+'_score');rows=list(csv.DictReader((directory/'predictions.csv').open()));metrics=json.loads((directory/'metrics.json').read_text());counts={}
    for r in rows:
        p=[float(r['p_'+c]) for c in LABELS]
        assert min(p)>=0 and abs(sum(p)-1)<1e-5 and r['prediction']==LABELS[argmax(p)]
    for method,result in metrics.items():
        selected=[r for r in rows if r['method']==method];check(calculate(selected),result['image'])
        if name!='dataset':
            check(calculate(selected),result['grouped']['frame']);check(calculate(selected,True),result['grouped']['hold'])
            for instructor,result2 in result['grouped']['instructor_id'].items():
                part=[r for r in selected if r['instructor_id']==instructor]
                check(calculate(part),result2['frame']);check(calculate(part,True),result2['hold'])
        counts[method]=len(selected)
    assert len(metrics)==6
    report[name]={'status':'pass','method_rows':counts}
rows=list(csv.DictReader((ROOT/'fit/validation_predictions.csv').open()));selection=json.loads((ROOT/'fit/selection.json').read_text())
for method,entry in selection.items():
    scores={}
    for epoch,expected in entry['validation'].items():
        selected=[r for r in rows if r['method']==method and r['epoch']==epoch]
        actual=calculate(selected);check(actual,expected);scores[int(epoch)]=actual['macro_f1']
    assert entry['epoch']==max(scores,key=lambda e:(scores[e],-e))
report['validation_selection']={'status':'pass','epochs':{k:v['epoch'] for k,v in selection.items()}}
(ROOT/'metric_recalculation.json').write_text(json.dumps(report,indent=2)+'\n')
print('Standalone metric/hold/per-instructor/selection recalculation passed.')
