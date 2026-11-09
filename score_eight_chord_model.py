"""Freeze and compare a new image candidate on unchanged and new-instructor inputs."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import time
import numpy as np
import eight_chord_neural as neural
from supervised_model import sha256
from train_basic_chords import save, metrics, exclusion

ROOT = Path('results/eight_chord_broad_2026_11_09')


def summarize(records):
    return metrics([neural.LABELS.index(r['truth']) for r in records], [neural.LABELS.index(r['prediction']) for r in records])


def frame_records(rows, probabilities):
    return [{'truth': r['chord'], 'prediction': neural.LABELS[int(p)], 'hold_id': r.get('hold_id'),
             'probabilities': q.tolist()} for r, p, q in zip(rows, neural.labels_from(probabilities), probabilities)]


def hold_records(rows, probabilities):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['hold_id']].append(i)
    return [{'hold_id': hold, 'truth': rows[ids[0]]['chord'], 'samples': len(ids),
             'prediction': neural.LABELS[int(neural.labels_from(probabilities[ids].mean(0)[None])[0])],
             'probabilities': probabilities[ids].mean(0).tolist()} for hold, ids in groups.items()]


def main():
    import torch
    from ta_chords_experiment import load_inputs
    from joint_graph_experiment import DATA
    from upload_tabs import analyze_video
    if (ROOT / 'results.json').exists():
        raise FileExistsError('Preserve the first model5 score')
    torch.set_num_threads(4)
    paths = {'model4_control': Path('results/eight_chord_neural_2026_11_09/finetuned.pt'),
             'model5_primary': ROOT / 'finetuned.pt'}
    fresh = Path('scratch/eight_chord_instructor_20261109')
    new_receipt = json.loads((fresh / 'receipt.json').read_text())
    if sha256(fresh / 'inputs.npz') != new_receipt['inputs_sha256'] or sha256(fresh / 'rows.json') != new_receipt['rows_sha256']:
        raise ValueError('New instructor inputs changed')
    frozen = {name: sha256(path) for name, path in paths.items()}
    for name, path in paths.items():
        receipt = json.loads((path.parent / 'artifacts.json').read_text())
        if frozen[name] != receipt['checkpoints'][path.name]:
            raise ValueError('Checkpoint changed before scoring')
    save(ROOT / 'comparison_freeze.json', {'models': frozen, 'fresh_instructor_inputs': new_receipt['inputs_sha256'],
         'fresh_labels_before_model_scores': True, 'both_models_frozen_before_new_instructor_forward_passes': True})
    fresh_rows = json.loads((fresh / 'rows.json').read_text())
    with np.load(fresh / 'inputs.npz', allow_pickle=False) as z:
        fresh_images = z['images']
    data = Path('scratch/eight_chord_broad_20261109')
    rows = json.loads((data / 'rows.json').read_text()); ids = [i for i, r in enumerate(rows) if r['split'] == 'development']
    held_rows = [rows[i] for i in ids]
    with np.load(data / 'inputs.npz', allow_pickle=False) as z:
        held_images = z['images'][ids]
    old_rows, old_images, _ = load_inputs(DATA, 'evaluation')
    excluded = exclusion()
    results, ledgers, runtimes = {}, {}, {}
    for name, path in paths.items():
        model, _ = neural.load_checkpoint(path)
        fresh_p = neural.probabilities(model, fresh_images)
        held_p = neural.probabilities(model, held_images)
        old_p = neural.probabilities(model, old_images)
        records = {'fresh_instructor_frames': frame_records(fresh_rows, fresh_p),
             'fresh_instructor_holds': hold_records(fresh_rows, fresh_p),
             'video_development_frames': frame_records(held_rows, held_p),
             'video_development_holds': hold_records(held_rows, held_p)}
        for split, key in [('secondary', 'will_reused_frames'), ('hf_test', 'hf_reused_photos')]:
            ids = [i for i, r in enumerate(old_rows) if r['split'] == split]
            records[key] = frame_records([old_rows[i] for i in ids], old_p[ids])
        for filtered, key in [(False, 'tutorial_original_holds'), (True, 'tutorial_filtered_holds')]:
            ids = [i for i, r in enumerate(old_rows) if r['split'] == 'external' and (not filtered or r['instructor_id'] != excluded)]
            records[key] = hold_records([old_rows[i] for i in ids], old_p[ids])
        summaries = {key: summarize(values) for key, values in records.items()}
        predictor = neural.Predictor(path); clips = {}
        for chord in ('G', 'C', 'D', 'Em', 'Am'):
            result = analyze_video(Path('data/recorded_strums/clips') / (chord + '_strum3.mp4'), (.45, .20, .92, .85), predictor)
            counts = Counter(r['chord'] for r in result['samples'])
            clips[chord] = {'n': len(result['samples']), 'correct': counts[chord], 'calls': dict(counts), 'segments': result['segments']}
        fresh_score = summaries['fresh_instructor_holds']
        fresh_pass = fresh_score['correct'] >= 12 and all(fresh_score['per_class'][c]['correct'] >= 1 for c in neural.LABELS[:-1])
        held = summaries['video_development_holds']
        held_pass = held['macro_f1_present_chords'] >= .8 and all(held['per_class'][c]['recall'] is not None and held['per_class'][c]['recall'] >= .6 for c in ('G', 'C', 'D', 'A', 'E', 'Am', 'Dm'))
        results[name] = {'model_sha256': frozen[name], 'benchmarks': summaries, 'known_input_clips': clips,
             'fresh_eight_chord_pilot_target_passed': fresh_pass, 'original_seven_chord_target_passed': held_pass}
        ledgers[name] = records
        times = []
        for i in range(110):
            start = time.perf_counter(); predictor.predict_bgr(fresh_images[i % 10][..., ::-1].copy())
            if i >= 10:
                times.append((time.perf_counter() - start) * 1000)
        runtimes[name] = {'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95)), 'warmup': 10, 'calls': 100,
                          'scope': 'Preprocessing and CPU image inference; video decode, UI and export excluded'}
        print(name, json.dumps({'benchmarks': {k: {c: f'{v["correct"]}/{v["total"]}' for c, v in r['per_class'].items() if v['total']} for k, r in summaries.items()},
             'fresh_target_passed': fresh_pass, 'held_target_passed': held_pass, 'clips': {c: f'{r["correct"]}/{r["n"]}' for c, r in clips.items()}}), flush=True)
    save(ROOT / 'results.json', results); save(ROOT / 'predictions.json', ledgers); save(ROOT / 'latency.json', runtimes)


if __name__ == '__main__':
    main()
