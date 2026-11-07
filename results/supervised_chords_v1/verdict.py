"""Apply the predeclared gate; no automatic model replacement."""
import argparse
import copy
import json
from pathlib import Path

CANDIDATE = 'hand_finetuned'
CONTROLS = ('appearance_hand','hand_frozen','appearance_context','context_frozen',
            'context_finetuned','constant_C','constant_G','constant_D')


def gate(results):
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
    metric={'macro_f1':.80,'recall':dict.fromkeys(('C','G','D'),.80)}
    control={'macro_f1':.60,'recall':dict.fromkeys(('C','G','D'),.60)}
    results={CANDIDATE:{'hold':metric,'instructor_id':{'a':{'hold':metric},'b':{'hold':metric}}}}
    results.update({key:{'hold':control,'instructor_id':{'a':{'hold':control},'b':{'hold':control}}} for key in CONTROLS})
    assert gate(results)['passes_single_seed']
    bad=copy.deepcopy(results);bad[CANDIDATE]['instructor_id']['b']['hold']['recall']['G']=.4
    assert not gate(bad)['passes_single_seed']
    bad=copy.deepcopy(results);bad['context_finetuned']['hold']['macro_f1']=.76
    assert not gate(bad)['passes_single_seed']
    bad=copy.deepcopy(results);bad['hand_frozen']['instructor_id']['a']['hold']['macro_f1']=.8
    assert not gate(bad)['passes_single_seed']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics',type=Path);parser.add_argument('--confirmation',type=Path)
    parser.add_argument('--exposed',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args();self_check()
    if args.metrics:
        result={'initial':gate(json.loads(args.metrics.read_text())), 'external_already_exposed':args.exposed}
        result['confirmation']=gate(json.loads(args.confirmation.read_text())) if args.confirmation else None
        result['eligible_for_reviewed_promotion']=bool(not args.exposed and result['initial']['passes_single_seed'] and result['confirmation'] and result['confirmation']['passes_single_seed'])
        result['policy']='No automatic replacement. Corrections on exposed development cannot replace V5; seed582 confirmation required for initial candidate.'
        text=json.dumps(result,indent=2)+'\n'
        if args.output:
            with args.output.open('x') as stream:stream.write(text)
        print(text)
