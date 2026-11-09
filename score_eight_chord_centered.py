"""Evaluate the frozen centered model on all existing scopes, without scoring training rows."""
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
import eight_chord_neural as neural
from eight_chord_centered import ROOT, WORK, PARENT, Predictor, center_rgb, inputs
from score_eight_chord_model import frame_records, hold_records, summarize
from supervised_model import sha256
from train_basic_chords import save, exclusion


def main():
    import torch
    from ta_chords_experiment import load_inputs
    from joint_graph_experiment import DATA
    from upload_tabs import analyze_video
    if (ROOT / 'results.json').exists():
        raise FileExistsError('Preserve first centered scores')
    torch.set_num_threads(4)
    predictor = Predictor(); path = ROOT / 'finetuned.pt'
    save(ROOT / 'comparison_freeze.json', {'model_sha256': sha256(path), 'data_audit_sha256': sha256(ROOT / 'data_audit.json'),
         'frozen_before_scores': True, 'instructor_scope': 'Repeated exposed Good Guitarist development, not a new blind test'})
    rows, images, available, _ = inputs()
    records = {}
    for split, prefix in [('new_pilot', 'repeated_instructor'), ('development', 'video_development')]:
        ids = [i for i, r in enumerate(rows) if r['split'] == split]
        p = neural.probabilities(predictor.model, images[ids]); p[~available[ids]] = np.eye(9)[-1]
        rr = [rows[i] for i in ids]
        records[prefix + '_frames'] = frame_records(rr, p); records[prefix + '_holds'] = hold_records(rr, p)
    old_rows, old_images, _ = load_inputs(DATA, 'evaluation')
    centered, old_available, decisions = [], [], []
    for i, im in enumerate(old_images):
        value, ok, box = center_rgb(im, predictor.detector); centered.append(value); old_available.append(ok)
        decisions.append({'index': i, 'available': ok, 'box': box})
    p = neural.probabilities(predictor.model, np.stack(centered)); p[~np.array(old_available)] = np.eye(9)[-1]
    for split, key in [('secondary', 'will_reused_frames'), ('hf_test', 'hf_reused_photos')]:
        ids = [i for i, r in enumerate(old_rows) if r['split'] == split]
        records[key] = frame_records([old_rows[i] for i in ids], p[ids])
    for filtered, key in [(False, 'tutorial_original_holds'), (True, 'tutorial_filtered_holds')]:
        ids = [i for i, r in enumerate(old_rows) if r['split'] == 'external' and (not filtered or r['instructor_id'] != exclusion())]
        records[key] = hold_records([old_rows[i] for i in ids], p[ids])
    summaries = {key: summarize(rr) for key, rr in records.items()}; clips = {}
    for chord in ('G', 'C', 'D', 'Em', 'Am'):
        result = analyze_video(Path('data/recorded_strums/clips') / (chord + '_strum3.mp4'), (.45, .20, .92, .85), predictor)
        counts = Counter(r['chord'] for r in result['samples'])
        clips[chord] = {'n': len(result['samples']), 'correct': counts[chord], 'calls': dict(counts), 'segments': result['segments']}
    primary = summaries['repeated_instructor_holds']
    passed = primary['correct'] >= 12 and all(primary['per_class'][c]['correct'] >= 1 for c in neural.LABELS[:-1])
    result = {'model_sha256': sha256(path), 'benchmarks': summaries, 'known_input_clips': clips,
         'eight_chord_development_target_passed': passed,
         'scope': 'Good Guitarist and all other benchmarks are now exposed development. No new blind result.'}
    with np.load(PARENT / 'inputs.npz', allow_pickle=False) as z:
        originals = z['images'][[i for i, r in enumerate(rows) if r['split'] == 'new_pilot']]
    times = []
    for i in range(40):
        start = time.perf_counter(); predictor.predict_bgr(originals[i % 32][..., ::-1].copy())
        if i >= 8:
            times.append((time.perf_counter() - start) * 1000)
    save(ROOT / 'results.json', {'model8_centered': result}); save(ROOT / 'predictions.json', {'model8_centered': records})
    save(ROOT / 'old_crop_decisions.json', decisions)
    save(ROOT / 'latency.json', {'model8_centered': {'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95)),
         'warmup': 8, 'calls': 32, 'scope': 'CPU source-field preprocessing, hand detection/crop and image inference; video/UI excluded'}})
    print(json.dumps({'benchmarks': {k: {c: f'{v["correct"]}/{v["total"]}' for c, v in r['per_class'].items() if v['total']} for k, r in summaries.items()},
         'development_target_passed': passed, 'clips': {c: f'{r["correct"]}/{r["n"]}' for c, r in clips.items()}}), flush=True)


if __name__ == '__main__':
    main()
