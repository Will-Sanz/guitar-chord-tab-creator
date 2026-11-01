"""Evaluate existing audio evidence separately on the frozen visual timestamps."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from audio_check import chord_evidence, read_audio
from core import UNKNOWN, metrics
from online_experiment import LABELS, check_source


def estimate_at(windows, seconds):
    for row in windows:
        if row['start_seconds'] <= seconds < row['end_seconds']:
            return row['estimate'] if row['estimate'] in LABELS else UNKNOWN
    return UNKNOWN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new output directory')
    fixture = [dict(start_seconds=0, end_seconds=1, estimate='G'),
               dict(start_seconds=1, end_seconds=2, estimate='Am')]
    assert estimate_at(fixture, .99) == 'G'
    assert estimate_at(fixture, 1.) == UNKNOWN
    assert estimate_at(fixture, 2.) == UNKNOWN
    protocol = json.loads((ROOT/'data/online_pilot/protocol_v5.json').read_text())
    samples = [r for r in json.loads((ROOT/'results/online_pilot_v5/sample_manifest.json').read_text())
               if r['split'] == 'valid']
    hashes = {}
    audio = {}
    for source in protocol['online_sources'] + protocol['local_sources']:
        path = source['video']
        if path in {r['video'] for r in samples}:
            hashes[path] = check_source(ROOT/path, source)
            y, sr = read_audio(ROOT/path)
            audio[path] = chord_evidence(y, sr)
    assert set(audio) == {r['video'] for r in samples}
    predicted = [estimate_at(audio[r['video']], r['seconds']) for r in samples]
    truth = [r['chord'] for r in samples]
    result = metrics(truth, predicted, LABELS)
    grouped = {}
    for row, pred in zip(samples, predicted):
        group = grouped.setdefault(row['source_group'], {'truth':row['chord'], 'predictions':[]})
        group['predictions'].append(pred)
    sources = [{'source_group':name, 'truth':row['truth'],
                'majority_prediction':Counter(row['predictions']).most_common(1)[0][0]}
               for name, row in grouped.items()]
    result.update(sources=sources, source_majority_accuracy=sum(r['truth']==r['majority_prediction'] for r in sources)/len(sources))
    args.output.mkdir(parents=True)
    (args.output/'metrics.json').write_text(json.dumps({
        'procedure':json.loads(Path(__file__).with_name('procedure.json').read_text()),
        'source_sha256':hashes, 'results':result,
        'constant_D':metrics(truth, ['D']*len(truth), LABELS),
        'development_only':True, 'self_checks_passed':True}, indent=2)+'\n')
    (args.output/'audio_windows.json').write_text(json.dumps(audio, indent=2)+'\n')
    with (args.output/'predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['video','source_group','seconds','truth','audio_estimate'])
        writer.writerows((r['video'],r['source_group'],r['seconds'],r['chord'],p) for r,p in zip(samples,predicted))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
