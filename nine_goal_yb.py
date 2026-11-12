"""Acquire a license-verified complete nine-chord performer; screen annotation candidates."""
import argparse
import json
from pathlib import Path
from audio_check import read_audio, chord_evidence
from supervised_model import sha256

WORK = Path('scratch/nine_goal_20261111')
OUT = Path('results/nine_goal_2026_11_11')
CLIPS = {'G': 'WUVjzldGbL0', 'C': 'VWt9_S8aQtA', 'D': '7Wvg6OOkng0', 'A': 'NWDxKtmkNhg',
         'E': 'ECgPAAp3iho', 'Em': 'HY2SFb8cNIA', 'Am': 'idBDln3Tmeo', 'Dm': '4gCp4DOTRjk', 'F': 'dvtVS7J9QOM'}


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
    target = OUT / 'yb_annotation_candidates.json'
    if target.exists(): raise FileExistsError('Preserve first annotation screening')
    sources = json.loads((OUT / 'yb_series_sources.json').read_text()); result = []
    for source in sources:
        name = prefix(source['chord']); path = WORK / (name + '_audio.m4a')
        if sha256(path) != source['audio_sha256']: raise ValueError('Changed audio source')
        audio, sr = read_audio(path); evidence = chord_evidence(audio, sr)
        candidates = [r for r in evidence if 20 <= r['start_seconds'] < len(audio) / sr - 20
            and r['estimate'] == source['chord'] and r['cosine_score'] >= .85 and r['margin'] >= .05]
        selected = []
        for candidate in sorted(candidates, key=lambda r: (-r['cosine_score'], r['start_seconds'])):
            if all(abs(candidate['start_seconds'] - r['start_seconds']) >= 4 for r in selected): selected.append(candidate)
            if len(selected) == 3: break
        result.append({'chord': source['chord'], 'video_id': source['video_id'], 'candidates': selected,
            'status': 'Not ground truth; exact video crop/shape review required before training admission'})
        print(source['chord'], 'candidate seconds', [r['start_seconds'] for r in selected], flush=True)
    target.write_text(json.dumps({'purpose': 'Annotation screening only; prediction stays vision-only', 'holds': result, 'code_sha256': sha256(__file__)}, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('command', choices=('download', 'screen'))
    {'download': download, 'screen': screen}[parser.parse_args().command]()
