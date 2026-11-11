"""Recount the balanced pilot from committed ledgers without media or Torch."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = ('G', 'C', 'D', 'A', 'E', 'Em', 'Am', 'Dm', 'F', 'unknown')


def read(name):
    return json.loads((ROOT / name).read_text())


def main():
    freeze = read('candidate_freeze.json'); inputs = read('input_freeze.json')
    assert hashlib.sha256((ROOT / 'candidate.pt').read_bytes()).hexdigest() == freeze['candidate_sha256']
    assert hashlib.sha256((ROOT.parents[1] / 'balanced_nine.py').read_bytes()).hexdigest() == freeze['code_sha256']
    assert hashlib.sha256((ROOT / 'training_declaration.json').read_bytes()).hexdigest() == freeze['training_declaration_sha256']
    assert hashlib.sha256((ROOT / 'PROTOCOL.md').read_bytes()).hexdigest() == freeze['protocol_sha256']
    assert hashlib.sha256((ROOT / 'PROTOCOL_INITIAL.md').read_bytes()).hexdigest() == inputs['protocol_sha256']
    assert read('input_review.json')['admitted'] and freeze['frozen_before_final_inference']
    results, ledger = read('final_results.json'), read('final_predictions.json')
    for name, scopes in results.items():
        for scope, metrics in scopes.items():
            rr = ledger[name][scope]
            for unit in ('holds', 'frames'):
                rows = rr[unit]; metric = metrics[unit]; counts = Counter((r['truth'], r['prediction']) for r in rows)
                assert [[counts[a, b] for b in LABELS] for a in LABELS] == metric['confusion']
                correct = sum(r['truth'] == r['prediction'] for r in rows)
                assert (correct, len(rows)) == (metric['correct'], metric['total'])
                assert abs(correct / len(rows) - metric['accuracy']) < 1e-12
                for r in rows:
                    p = r['probabilities']; assert len(p) == 10 and all(0 <= x <= 1 for x in p) and abs(sum(p) - 1) < 1e-5
                    label = LABELS[max(range(10), key=p.__getitem__)] if max(p) >= .4 else 'unknown'
                    assert label == r['prediction']
            for hold in rr['holds']:
                frames = [r for r in rr['frames'] if r['id'].startswith(hold['id'] + '_')]
                assert len(frames) == hold['samples'] == 5
                assert all(abs(sum(r['probabilities'][i] for r in frames) / 5 - hold['probabilities'][i]) < 1e-6 for i in range(10))
            support = Counter(r['truth'] for r in rr['holds'])
            assert support == Counter({c: 2 if scope == 'balanced_final' else 1 for c in LABELS[:-1]})
    base, new = results['deployed_control'], results['adapted_candidate']
    expected = {'overall_improved': new['balanced_final']['holds']['correct'] > base['balanced_final']['holds']['correct'],
        'neither_final_performer_regressed': all(new[s]['holds']['correct'] >= base[s]['holds']['correct'] for s in ('fitchett', 'nutrition')),
        'recognized_chords_preserved': all(new['balanced_final']['holds']['per_class'][c]['correct'] >= base['balanced_final']['holds']['per_class'][c]['correct'] for c in LABELS[:-1])}
    assert read('decision.json')['gates'] == expected
    assert read('decision.json')['new_source_improvement_passed'] == all(expected.values())
    assert read('training_declaration.json')['final_performers_excluded']
    return {'balanced_final_holds': 18, 'per_chord_holds': 2, 'final_performers': 2,
            'deployed_correct': base['balanced_final']['holds']['correct'], 'adapted_correct': new['balanced_final']['holds']['correct'],
            'gates': expected, 'all_saved_confusions_and_probability_averages_recounted': True}


if __name__ == '__main__':
    value = main(); (ROOT / 'verification.json').write_text(json.dumps(value, indent=2) + '\n'); print(json.dumps(value))
