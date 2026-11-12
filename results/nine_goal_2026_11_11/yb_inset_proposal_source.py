"""Acquire a license-verified complete nine-chord performer; screen annotation candidates."""
import argparse
import json
from pathlib import Path
from supervised_model import sha256

WORK = Path('scratch/nine_goal_20261111')
OUT = Path('results/nine_goal_2026_11_11')
CLIPS = {'G': 'WUVjzldGbL0', 'C': 'VWt9_S8aQtA', 'D': '7Wvg6OOkng0', 'A': 'NWDxKtmkNhg',
         'E': 'ECgPAAp3iho', 'Em': 'HY2SFb8cNIA', 'Am': 'idBDln3Tmeo', 'Dm': '4gCp4DOTRjk', 'F': 'dvtVS7J9QOM'}
# Exact reviewed first-position demonstrations; alternate-position barres and branding clips are excluded.
HOLDS = {'G': 62., 'C': 65., 'D': 67., 'A': 136., 'E': 62., 'Em': 49., 'Am': 65., 'Dm': 63., 'F': 76.}


def prefix(chord): return 'ybF' if chord == 'F' else 'yb_' + chord


def download():
    import yt_dlp
    creator = json.loads((WORK / 'ybF.info.json').read_text())['channel_id']; rows = []
    for chord, video in CLIPS.items():
        name = prefix(chord); metadata = WORK / (name + '.info.json'); url = 'https://www.youtube.com/watch?v=' + video
        options = {'quiet': True, 'noprogress': True, 'js_runtimes': {'node': {}}, 'remote_components': {'ejs:github'}}
        with yt_dlp.YoutubeDL(options) as downloader:
            meta = json.loads(metadata.read_text()) if metadata.exists() else downloader.extract_info(url, download=False)
        if meta.get('id') != video or meta.get('channel_id') != creator or meta.get('license') != 'Creative Commons Attribution license (reuse allowed)':
            raise ValueError('Wrong creator/source or no verified reuse license')
        if not metadata.exists(): metadata.write_text(json.dumps(meta))
        for suffix, extension, formats in [('', 'mp4', 'bestvideo[height<=720][ext=mp4]/best[height<=720]'), ('_audio', 'm4a', 'bestaudio[ext=m4a]')]:
            path = WORK / (name + suffix + '.' + extension)
            if not path.exists():
                with yt_dlp.YoutubeDL({**options, 'format': formats, 'outtmpl': str(path)}) as downloader: downloader.download([url])
        rows.append({'chord': chord, 'video_id': video, 'creator': meta['channel'], 'channel_id': creator,
            'title': meta['title'], 'license': meta['license'], 'url': url, 'metadata_sha256': sha256(metadata),
            'video_sha256': sha256(WORK / (name + '.mp4')), 'audio_sha256': sha256(WORK / (name + '_audio.m4a')),
            'status': 'Candidate training source only; no frames admitted yet'})
        print('Verified full-performer source', chord, flush=True)
    assert len(rows) == 9
    (OUT / 'yb_series_sources.json').write_text(json.dumps(rows, indent=2) + '\n')


def screen():
    from audio_check import read_audio, chord_evidence
    target = OUT / 'yb_annotation_candidates.json'
    if target.exists(): raise FileExistsError('Preserve first annotation screening')
    sources = json.loads((OUT / 'yb_series_sources.json').read_text()); result = []
    for source in sources:
        name = prefix(source['chord']); path = WORK / (name + '_audio.m4a')
        if sha256(path) != source['audio_sha256']: raise ValueError('Changed audio source')
        audio, sr = read_audio(path); evidence = chord_evidence(audio, sr)
        candidates = [r for r in evidence if 20 <= r['start_seconds'] < len(audio) / sr - 20
            and r['best_candidate'] == source['chord'] and r['cosine_score'] >= .68 and r['margin'] >= .005]
        selected = []
        for candidate in sorted(candidates, key=lambda r: (-r['cosine_score'], r['start_seconds'])):
            if all(abs(candidate['start_seconds'] - r['start_seconds']) >= 4 for r in selected): selected.append(candidate)
            if len(selected) == 3: break
        result.append({'chord': source['chord'], 'video_id': source['video_id'], 'candidates': selected,
            'status': 'Not ground truth; exact video crop/shape review required before training admission'})
        print(source['chord'], 'candidate seconds', [r['start_seconds'] for r in selected], flush=True)
    target.write_text(json.dumps({'purpose': 'Broad annotation shortlist only; prediction stays vision-only',
        'criteria': 'Best template is intended chord, cosine>=.68, margin>=.005; at most3 windows separated4s. Exact visual review required.',
        'revision_reason': 'Initial .85/.05screen left six classes empty due to low real-guitar template cosine scores; strict result retained. No model scores used to change screening.',
        'holds': result, 'code_sha256': sha256(__file__)}, indent=2) + '\n')


def prepare():
    from collections import Counter
    import cv2
    import numpy as np
    from guifir_pose import JointEstimator
    from joint_graph_experiment import assets_check
    from nine_goal_native import native_hand_field
    from predict import crop_roi
    from supervised_model import prepare_rgb
    target = WORK / 'yb_inputs.npz'
    if target.exists(): raise FileExistsError('Preserve reviewed complete-performer cohort')
    sources = json.loads((OUT / 'yb_series_sources.json').read_text()); assets_check(); cv2.setNumThreads(2)
    estimator = JointEstimator(); rows, images, raw, availability, gallery = [], [], [], [], []
    region = (.615, 0, .995, .405)
    for source in sources:
        chord = source['chord']; start = HOLDS[chord]; video = WORK / (prefix(chord) + '.mp4')
        if sha256(video) != source['video_sha256']: raise ValueError('Changed licensed video source')
        cap = cv2.VideoCapture(str(video)); pair = []
        try:
            for sample in range(10):
                seconds = start + sample / 5
                cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000); ok, frame = cap.read()
                if not ok: raise ValueError('Undecodable admitted training frame')
                prepared = prepare_rgb(crop_roi(frame, region)[0]); canonical, aligned = native_hand_field(frame, region, estimator)
                raw.append(prepared); images.append(canonical); availability.append(aligned)
                rows.append({'chord': chord, 'corpus': 'ybF', 'instructor_id': source['channel_id'], 'group': 'yb_complete_' + chord,
                    'hold_id': 'yb_complete_' + chord, 'seconds': seconds, 'roi': region, 'video_id': source['video_id']})
                if sample in (0, 9):
                    tile = np.concatenate([prepared, canonical], 1).copy(); cv2.putText(tile, chord + ' ' + str(seconds), (3, 18), 0, .5, (255, 0, 0), 1); pair.append(tile[..., ::-1])
            gallery.append(np.concatenate(pair, 1))
        finally: cap.release()
    assert Counter(r['chord'] for r in rows) == Counter({c: 10 for c in CLIPS}) and len(rows) == 90
    np.savez_compressed(target, images=np.stack(images), raw=np.stack(raw), available=np.array(availability))
    (WORK / 'yb_rows.json').write_text(json.dumps(rows, indent=2) + '\n')
    (OUT / 'yb_input_freeze.json').write_text(json.dumps({'cache_sha256': sha256(target), 'rows_sha256': sha256(WORK / 'yb_rows.json'),
        'sources_sha256': sha256(OUT / 'yb_series_sources.json'), 'code_sha256': sha256(__file__), 'fields': 90, 'holds': 9,
        'class_counts': dict(Counter(r['chord'] for r in rows)), 'aligned_fields': int(sum(availability)),
        'status': 'Review exact first/last crops before admission; provisional teacher labels, not90 independent examples',
        'scope': 'Eight first-position open chord shapes plus first-position F; no alternative-position barre examples admitted'}, indent=2) + '\n')
    for start in range(0, len(gallery), 3): cv2.imwrite(str(WORK / f'yb_admission_review_{start//3}.jpg'), np.concatenate(gallery[start:start+3], 0))
    print('Prepared balanced90fields /9holds; exact crop review required.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('command', choices=('download', 'screen', 'prepare'))
    {'download': download, 'screen': screen, 'prepare': prepare}[parser.parse_args().command]()
