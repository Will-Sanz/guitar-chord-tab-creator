"""Independently recount saved decisions and enforce nine-chord promotion checks."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def main():
    checked = 0
    assert hashlib.sha256((ROOT / 'PROTOCOL_INITIAL.md').read_bytes()).hexdigest() == read(ROOT / 'data_audit.json')['protocol_sha256']
    for folder in ('eight', 'eight_softmax', 'nine', 'nine_f_route', 'nine_finetune'):
        results = read(ROOT / folder / 'results.json'); ledger = read(ROOT / folder / 'predictions.json')
        if folder in ('nine_f_route', 'nine_finetune'):
            results, ledger = {'candidate': results}, {'candidate': ledger}
        for name, scopes in results.items():
            for scope, metric in scopes.items():
                rows = ledger[name][scope]; labels = list(metric['per_class']); counts = Counter((r['truth'], r['prediction']) for r in rows)
                matrix = [[counts[a, b] for b in labels] for a in labels]
                assert matrix == metric['confusion'], (folder, name, scope, 'confusion')
                correct = sum(r['truth'] == r['prediction'] for r in rows)
                assert (correct, len(rows)) == (metric['correct'], metric['total'])
                assert abs(metric['accuracy'] - correct / len(rows)) < 1e-12
                for r in rows:
                    p = r['probabilities']; assert len(p) == len(labels) and all(0 <= q <= 1 for q in p) and abs(sum(p) - 1) < 1e-5
                    expected = labels[max(range(len(p)), key=p.__getitem__)] if max(p) >= .4 else 'unknown'
                    assert expected == r['prediction']
                checked += len(rows)
    old = read(ROOT / 'eight_softmax/results.json')['retained_model7']
    for scope, expected in {'good_guitarist': 9, 'marty': 14, 'released': 61, 'tutorial': 24, 'will': 2, 'hf': 22}.items():
        assert old[scope]['correct'] == expected, ('baseline reproduction', scope)
    base = read(ROOT / 'nine/results.json')['retained_model7']
    candidate = read(ROOT / 'nine_f_route/results.json')
    sources = ('good_guitarist', 'marty', 'released')
    assert sum(candidate[s]['balanced_accuracy'] for s in sources) > sum(base[s]['balanced_accuracy'] for s in sources)
    assert sum(candidate[s]['correct'] for s in sources) >= sum(base[s]['correct'] for s in sources)
    for scope in base:
        for chord in ('G', 'C', 'D', 'A', 'E', 'Em', 'Am', 'Dm'):
            assert candidate[scope]['per_class'][chord]['correct'] >= base[scope]['per_class'][chord]['correct']
    f = candidate['released']['per_class']['F']; assert f['total'] == 12 and f['correct'] / f['total'] >= .5
    assert candidate['f_photo_test']['per_class']['F']['correct'] >= 1
    freeze = read(ROOT / 'nine_f_route/freeze.json')
    path = ROOT / 'nine/model7_features.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == freeze['f_detector_sha256']
    return {'saved_decisions_recounted': checked, 'retained_model7_reproduced': True, 'nine_f_route_promotion_passed': True,
            'all_existing_chord_correct_counts_preserved': True, 'f_released_holds': f,
            'limits': 'Exposed development sources and correlated frames; only two reserved F photographs, unresolved public-person overlap.'}


if __name__ == '__main__':
    result = main()
    (ROOT / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
