"""Score both frozen teaching-data variants, retaining all earlier comparison scopes."""
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
import basic_chords as kernel
import eight_chord_neural as neural
from eight_chord_teachers import ROOT, WORK, verify_inputs
from score_eight_chord_model import frame_records, hold_records, summarize
from supervised_model import sha256
from train_basic_chords import save, exclusion


def main():
    import torch
    from ta_chords_experiment import load_inputs
    from joint_graph_experiment import DATA
    from upload_tabs import HybridPredictor, analyze_video
    torch.set_num_threads(4); verify_inputs()
    if (ROOT / 'results.json').exists():
        raise FileExistsError('Preserve first teaching-model scores')
    frozen = {'model6_joints': sha256(ROOT / 'model.npz'), 'model7_image': sha256(ROOT / 'finetuned.pt')}
    assert frozen['model6_joints'] == json.loads((ROOT / 'model_receipt.json').read_text())['sha256']
    assert frozen['model7_image'] == json.loads((ROOT / 'artifacts.json').read_text())['checkpoints']['finetuned.pt']
    save(ROOT / 'comparison_freeze.json', {'models': frozen, 'new_instructor': 'Good Guitarist',
         'both_frozen_before_new_source_chord_inference': True, 'data_audit_sha256': sha256(ROOT / 'data_audit.json')})
    rows = json.loads((WORK / 'rows.json').read_text())
    with np.load(WORK / 'inputs.npz', allow_pickle=False) as z:
        images = z['images']
    with np.load(WORK / 'features.npz', allow_pickle=False) as z:
        features, available = z['features'], z['available']
    state = kernel.load_model(ROOT / 'model.npz'); model, _ = neural.load_checkpoint(ROOT / 'finetuned.pt')
    old_rows, old_images, _ = load_inputs(DATA, 'evaluation')
    encoder = HybridPredictor().encoder; old_x, old_ok = [], []
    for im in old_images:
        x, ok = encoder.features(im); old_x.append(x); old_ok.append(ok)
    old_x, old_ok = np.stack(old_x), np.array(old_ok)
    results, ledgers, runtime = {}, {}, {}
    for name in frozen:
        if name == 'model6_joints':
            p = kernel.predict(features, state, available); old_p = kernel.predict(old_x, state, old_ok)
            predictor = kernel.BasicPredictor(ROOT / 'model.npz')
        else:
            p = neural.probabilities(model, images); old_p = neural.probabilities(model, old_images)
            predictor = neural.Predictor(ROOT / 'finetuned.pt')
        records = {}
        for split, prefix in [('new_pilot', 'fresh_instructor'), ('development', 'video_development')]:
            ids = [i for i, r in enumerate(rows) if r['split'] == split]; rr = [rows[i] for i in ids]
            records[prefix + '_frames'] = frame_records(rr, p[ids]); records[prefix + '_holds'] = hold_records(rr, p[ids])
        for split, key in [('secondary', 'will_reused_frames'), ('hf_test', 'hf_reused_photos')]:
            ids = [i for i, r in enumerate(old_rows) if r['split'] == split]
            records[key] = frame_records([old_rows[i] for i in ids], old_p[ids])
        for filtered, key in [(False, 'tutorial_original_holds'), (True, 'tutorial_filtered_holds')]:
            ids = [i for i, r in enumerate(old_rows) if r['split'] == 'external' and (not filtered or r['instructor_id'] != exclusion())]
            records[key] = hold_records([old_rows[i] for i in ids], old_p[ids])
        summaries = {key: summarize(rr) for key, rr in records.items()}; clips = {}
        for chord in ('G', 'C', 'D', 'Em', 'Am'):
            result = analyze_video(Path('data/recorded_strums/clips') / (chord + '_strum3.mp4'), (.45, .20, .92, .85), predictor)
            counts = Counter(r['chord'] for r in result['samples'])
            clips[chord] = {'n': len(result['samples']), 'correct': counts[chord], 'calls': dict(counts), 'segments': result['segments']}
        primary = summaries['fresh_instructor_holds']
        passed = primary['correct'] >= 12 and all(primary['per_class'][c]['correct'] >= 1 for c in neural.LABELS[:-1])
        results[name] = {'model_sha256': frozen[name], 'benchmarks': summaries, 'known_input_clips': clips,
             'fresh_eight_chord_pilot_target_passed': passed}
        ledgers[name] = records
        ids = [i for i, r in enumerate(rows) if r['split'] == 'new_pilot']; times = []
        for i in range(40):
            start = time.perf_counter(); predictor.predict_bgr(images[ids[i % 32]][..., ::-1].copy())
            if i >= 8:
                times.append((time.perf_counter() - start) * 1000)
        runtime[name] = {'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95)), 'warmup': 8, 'calls': 32,
             'scope': 'CPU preprocessing and prediction, video decode and UI excluded'}
        print(name, json.dumps({'benchmarks': {k: {c: f'{v["correct"]}/{v["total"]}' for c, v in r['per_class'].items() if v['total']} for k, r in summaries.items()},
             'fresh_target_passed': passed, 'clips': {c: f'{r["correct"]}/{r["n"]}' for c, r in clips.items()}}), flush=True)
    save(ROOT / 'results.json', results); save(ROOT / 'predictions.json', ledgers); save(ROOT / 'latency.json', runtime)


if __name__ == '__main__':
    main()
