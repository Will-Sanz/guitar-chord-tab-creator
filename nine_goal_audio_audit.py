"""Tentative audio screening of licensed training labels; no audio prediction inputs."""
import json
from pathlib import Path
from audio_check import read_audio, chord_evidence
from supervised_model import sha256


def main():
    root = Path('results/nine_goal_2026_11_11'); work = Path('scratch/nine_goal_20261111')
    target = root / 'training_audio_crosscheck.json'
    if target.exists(): raise FileExistsError('Preserve first annotation cross-check')
    sources = json.loads((root / 'licensed_expanded_sources.json').read_text()); ledger = []; assets = {}
    for name, source in sources.items():
        path = work / (name + '_audio.m4a'); audio, sr = read_audio(path)
        assets[name] = {'source_id': source['id'], 'audio_sha256': sha256(path)}
        for chord, start in source['holds']:
            clip = audio[round(start * sr):round((start + 2) * sr)]
            if len(clip) < sr: raise ValueError('Truncated admitted audio interval')
            evidence = chord_evidence(clip, sr)
            confirmed = any(r['estimate'] == chord for r in evidence)
            conflicts = [r['estimate'] for r in evidence if r['estimate'] not in (chord, 'unknown') and r['margin'] >= .08 and r['cosine_score'] >= .85]
            ledger.append({'source': name, 'chord': chord, 'start': start, 'target_supported': confirmed,
                'strong_conflicting_candidates': conflicts, 'evidence': evidence})
            print(name, chord, start, 'candidates', [r['estimate'] for r in evidence], flush=True)
    assert len(ledger) == 26
    target.write_text(json.dumps({'method': 'Existing untrained36-template STFT-chroma diagnostic, two one-second windows per training hold',
        'warning': 'Tentative annotation screening only, not ground truth. Silence or speech does not establish wrong fingerings. Review conflicts visually; no automatic relabeling.',
        'prediction_remains_vision_only': True, 'assets': assets, 'holds': ledger, 'code_sha256': sha256(__file__)}, indent=2) + '\n')


if __name__ == '__main__': main()
