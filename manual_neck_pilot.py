"""Small training-only test of manually supplied outer-string references."""
import json
from pathlib import Path
import cv2
import numpy as np
from balanced_nine import score
from nine_joint_specialists import ROOT, WORK
from ta_edge_experiment import fit, predict
from train_basic_chords import save
from supervised_model import sha256

OUT = ROOT / 'manual_neck_pilot_2026_11_12'
# Image-reviewed outer-string cross sections, in prepared 224px coordinates.
# Several nuts are cropped/occluded: these are approximate visible references,
# not measured nut/third-fret labels or verified finger contacts.
QUADS = [
    [[0,108],[8,163],[86,146],[77,96]],
    [[0,125],[8,181],[106,163],[100,102]],
    [[120,24],[151,48],[77,144],[45,120]],
    [[121,24],[154,50],[78,147],[46,121]],
    [[173,70],[176,91],[22,109],[20,80]],
    [[165,69],[168,92],[22,110],[20,82]],
    [[89,82],[90,103],[9,101],[9,83]],
    [[126,97],[127,123],[17,122],[17,97]],
    [[106,74],[107,110],[13,119],[13,78]],
    [[100,73],[101,110],[13,114],[13,77]],
]


def string_coordinates(points, quad):
    points = np.asarray(points, np.float32)
    quad = np.asarray(quad, np.float32)
    if points.shape != (21, 2) or quad.shape != (4, 2) or not np.isfinite(quad).all():
        raise ValueError('Expected 21 joints and four finite reference points')
    if abs(cv2.contourArea(quad)) < 20 or not cv2.isContourConvex(quad):
        raise ValueError('Degenerate reference quadrilateral')
    h = cv2.getPerspectiveTransform(quad, np.float32([[0,0],[0,5],[1,5],[1,0]]))
    result = cv2.perspectiveTransform(points[None], h)[0, :, 1]
    if not np.isfinite(result).all(): raise ValueError('Invalid projected joints')
    return result.clip(-12, 12)


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / 'declaration.json').exists(): raise FileExistsError('Preserve first pilot')
    groups = json.loads((WORK / 'reference_pilot_holds.json').read_text())
    rows = json.loads((WORK / 'rows.json').read_text())
    details = json.loads((WORK / 'board_details.json').read_text())
    ids = [i for group in groups for i in group['ids']]
    pilot_rows = [rows[i] for i in ids]
    assert len(ids) == 100 and {r['chord'] for r in pilot_rows} == {'E', 'Am'}
    people = np.array([r['instructor_id'] for r in pilot_rows])
    save(OUT / 'declaration.json', {'scope': '100 training frames, 10 E/Am holds, five known creators; NOT an all-nine result',
        'protocol': 'Fixed gamma .25 ridge 1; whole-known-creator folds. Original441D vs original441D+21 manual string coordinates. No development/final fields.',
        'references': [{'hold_id': g['hold'], 'quad': q} for g,q in zip(groups, QUADS)],
        'limitations': 'AI approximate outer-string references, not precise nut/third-fret points; static first-frame reference within each short hold, possible drift. No contact labels. Selected confused pair is diagnostic only.',
        'code_sha256': sha256(__file__), 'features_sha256': sha256(WORK / 'features.npz'), 'points_sha256': sha256(WORK / 'board_details.json')})
    with np.load(WORK / 'features.npz', allow_pickle=False) as z: base = z['train'][ids]
    with np.load(WORK / 'images.npz', allow_pickle=False) as z: images = z['train']
    extra = []; cards = []
    for group, quad in zip(groups, QUADS):
        canvas = images[group['ids'][0]].copy()
        cv2.polylines(canvas, [np.int32(quad)], True, (255,0,0), 1)
        cards.append(canvas)
        for i in group['ids']:
            extra.append(string_coordinates(np.array(details[i]['hand_points'])[:, :2], quad))
    cv2.imwrite(str(WORK / 'manual_reference_overlay.jpg'), cv2.cvtColor(np.concatenate([np.concatenate(cards[:5],1),np.concatenate(cards[5:],1)],0), cv2.COLOR_RGB2BGR))
    results = {}
    for name, x in [('joints', base), ('manual_string_reference', np.c_[base, extra])]:
        p = np.zeros((100, 10))
        for held in sorted(set(people)):
            ti = np.flatnonzero(people != held); vi = np.flatnonzero(people == held)
            state = fit(x[ti], [pilot_rows[i] for i in ti], ('E','Am'), 1., gamma=.25)
            p[vi[:, None], [4,6]] = predict(x[vi], state)
        metrics, ledger = score(pilot_rows, p)
        save(OUT / (name + '_predictions.json'), ledger)
        results[name] = metrics
    save(OUT / 'results.json', {'comparisons': results, 'final_test_opened': False, 'website_changed': False,
        'decision': 'Diagnostic only; no website promotion or all-nine accuracy claim.'})
    print({name: m['holds']['correct'] for name,m in results.items()}, '/10 holds')


if __name__ == '__main__': main()
