"""Apply the predeclared gate; no automatic model replacement."""
import argparse
import copy
import json
import math
import hashlib
from pathlib import Path

CANDIDATE = 'hand_finetuned'
CONTROLS = ('appearance_hand','hand_frozen','appearance_context','context_frozen',
            'context_finetuned','constant_C','constant_G','constant_D')


def gate(results):
    instructors = {'jo_bywater','megan_lesle'}
    for name in (CANDIDATE,) + CONTROLS:
        arm = results[name]
        if set(arm['instructor_id']) != instructors:
            raise ValueError('Gate requires both frozen development instructors')
        units = [(arm['hold'],30)] + [(arm['instructor_id'][i]['hold'],15) for i in instructors]
        for metric,count in units:
            values = [metric['macro_f1']] + [metric['recall'][c] for c in ('C','G','D')]
            if metric['n'] != count or any(v is None or not math.isfinite(v) or not 0 <= v <= 1 for v in values):
                raise ValueError('Invalid gate score or mismatched hold count')
    candidate = results[CANDIDATE]
    failures = []
    units = [('aggregate', candidate['hold'])] + [(name, value['hold']) for name,value in candidate['instructor_id'].items()]
    for unit, metrics in units:
        if metrics['macro_f1'] < .60:
            failures.append(f'{unit}: macro F1 below .60')
        for chord in ('C','G','D'):
            if metrics['recall'][chord] is None or metrics['recall'][chord] < .50:
                failures.append(f'{unit}: {chord} recall below .50')
        for control in CONTROLS:
            other = results[control]['hold'] if unit == 'aggregate' else results[control]['instructor_id'][unit]['hold']
            gain = metrics['macro_f1'] - other['macro_f1']
            if (unit == 'aggregate' and gain < .05 - 1e-12) or (unit != 'aggregate' and gain <= 1e-12):
                failures.append(f'{unit}: insufficient F1 gain over {control} ({gain:+.6f})')
    return {'passes_single_seed':not failures, 'failures':failures}


def self_check():
    metric={'n':15,'macro_f1':.80,'recall':dict.fromkeys(('C','G','D'),.80)}
    control={'n':15,'macro_f1':.60,'recall':dict.fromkeys(('C','G','D'),.60)}
    results={CANDIDATE:{'hold':{**metric,'n':30},'instructor_id':{'jo_bywater':{'hold':metric},'megan_lesle':{'hold':metric}}}}
    results.update({key:{'hold':{**control,'n':30},'instructor_id':{'jo_bywater':{'hold':control},'megan_lesle':{'hold':control}}} for key in CONTROLS})
    assert gate(results)['passes_single_seed']
    bad=copy.deepcopy(results);bad[CANDIDATE]['instructor_id']['megan_lesle']['hold']['recall']['G']=.4
    assert not gate(bad)['passes_single_seed']
    bad=copy.deepcopy(results);bad['context_finetuned']['hold']['macro_f1']=.76
    assert not gate(bad)['passes_single_seed']
    bad=copy.deepcopy(results);bad['hand_frozen']['instructor_id']['jo_bywater']['hold']['macro_f1']=.8
    assert not gate(bad)['passes_single_seed']

    for broken in (float('nan'),float('inf'),None):
        bad=copy.deepcopy(results);bad[CANDIDATE]['hold']['macro_f1']=broken
        try:gate(bad)
        except ValueError:pass
        else:raise AssertionError('Invalid score passed')
    bad=copy.deepcopy(results);bad[CANDIDATE]['instructor_id']={}
    try:gate(bad)
    except ValueError:pass
    else:raise AssertionError('Missing instructor passed')


def check_confirmation(initial, confirmation):
    runs=[]
    for metrics_path,seed in ((initial,581),(confirmation,582)):
        provenance=json.loads((metrics_path.parent/'provenance.json').read_text())
        fit=Path(provenance['fit']);meta=json.loads((fit/'run_metadata.json').read_text())
        if meta['seed'] != seed or provenance['split'] != 'external':
            raise ValueError('Wrong confirmation seed/split')
        runs.append((fit,meta,json.loads((fit/'selection.json').read_text())))
    if any(runs[0][1][key] != runs[1][1][key] for key in ('manifest_sha256','inputs_sha256','weights_sha256')):
        raise ValueError('Confirmation data/weights changed')
    digest=hashlib.sha256((runs[0][0]/'selection.json').read_bytes()).hexdigest()
    for kind in ('hand','context'):
        selected=runs[1][2][kind]
        if selected.get('fixed_from_sha256') != digest or any(selected[key] != runs[0][2][kind][key] for key in ('frozen_epoch','finetuned_epoch')):
            raise ValueError('Confirmation budgets were not fixed from initial internal selection')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics',type=Path);parser.add_argument('--confirmation',type=Path)
    parser.add_argument('--exposed',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args();self_check()
    if args.metrics:
        if args.confirmation:check_confirmation(args.metrics,args.confirmation)
        result={'initial':gate(json.loads(args.metrics.read_text())), 'external_already_exposed':args.exposed}
        result['confirmation']=gate(json.loads(args.confirmation.read_text())) if args.confirmation else None
        result['eligible_for_reviewed_promotion']=bool(not args.exposed and result['initial']['passes_single_seed'] and result['confirmation'] and result['confirmation']['passes_single_seed'])
        result['policy']='No automatic replacement. Corrections on exposed development cannot replace V5; seed582 confirmation required for initial candidate.'
        text=json.dumps(result,indent=2)+'\n'
        if args.output:
            with args.output.open('x') as stream:stream.write(text)
        print(text)
