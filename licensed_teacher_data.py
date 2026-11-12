"""Prepare reviewed Creative Commons teaching holds, with all diagrams excluded."""
from collections import Counter
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from predict import crop_roi
from supervised_model import prepare_rgb, sha256
from train_basic_chords import save

WORK = Path('scratch/nine_goal_20261111')
OUT = Path('results/nine_goal_2026_11_11')
SOURCES = {
    'andy7': {'id': 'R_qmvyUDvEc', 'roi': (.43, 0, .99, .63),
        'holds': [('E', 88), ('A', 180), ('D', 298), ('G', 362), ('Em', 480), ('Am', 510), ('C', 600)]},
    'jared14': {'id': 'T3U71ds0Qp4', 'roi': (.55, .26, .99, .99),
        'holds': [('A', 306), ('C', 362), ('D', 380), ('E', 398), ('F', 412), ('G', 430), ('Am', 446), ('Dm', 486), ('Em', 506)]},
    'guideF': {'id': 'aKnvuVXAbYM', 'roi': (.25, .02, .83, .98),
        'holds': [('F', 70)]},
    'ybF': {'id': 'dvtVS7J9QOM', 'roi': (.65, 0, .99, .32), 'holds': [('F', 120)]},
    'jacob': {'id': 'iHEVEaVobXg', 'roi': (.67, .70, .99, .99),
        'hold_rois': {'G': (.55, .70, .83, .99)},
        'holds': [('Em', 120), ('E', 145), ('A', 245), ('Am', 295), ('D', 424), ('Dm', 486), ('C', 670), ('G', 820)]},
}


def download(sources=SOURCES):
    import yt_dlp
    WORK.mkdir(exist_ok=True)
    for name, source in sources.items():
        metadata = WORK / (name + '.info.json')
        options = {'quiet': True, 'noprogress': True, 'js_runtimes': {'node': {}}, 'remote_components': {'ejs:github'}}
        url = 'https://www.youtube.com/watch?v=' + source['id']
        with yt_dlp.YoutubeDL(options) as downloader:
            meta = json.loads(metadata.read_text()) if metadata.exists() else downloader.extract_info(url, download=False)
        if meta.get('id') != source['id'] or meta.get('license') != 'Creative Commons Attribution license (reuse allowed)':
            raise ValueError('Do not admit sources without verified reuse permission')
        if not metadata.exists(): metadata.write_text(json.dumps(meta))
        if not (WORK / (name + '.mp4')).exists():
            options.update(format='bestvideo[height<=720][ext=mp4]/best[height<=720]', outtmpl=str(WORK / (name + '.%(ext)s')))
            with yt_dlp.YoutubeDL(options) as downloader: downloader.download([url])


def prepare():
    target = WORK / 'licensed_expanded_inputs.npz'
    if target.exists(): raise FileExistsError('Preserve first admitted teacher cache')
    rows, images, sources, gallery = [], [], {}, []
    for name, source in SOURCES.items():
        metadata = WORK / (name + '.info.json'); meta = json.loads(metadata.read_text())
        assert meta['id'] == source['id'] and meta.get('license') == 'Creative Commons Attribution license (reuse allowed)'
        path = WORK / (name + '.mp4'); cap = cv2.VideoCapture(str(path))
        sources[name] = {**source, 'creator': meta['channel'], 'title': meta['title'], 'url': 'https://www.youtube.com/watch?v=' + source['id'],
            'channel_id': meta['channel_id'], 'license': meta['license'], 'video_sha256': sha256(path), 'metadata_sha256': sha256(metadata),
            'role': 'training only', 'changes': 'Temporal sampling, diagram-free crop, resize and padding; training augmentation separately declared'}
        try:
            for hold, (chord, start) in enumerate(source['holds']):
                tiles = []
                region = source.get('hold_rois', {}).get(chord, source['roi'])
                for sample in range(10):
                    seconds = start + sample / 5
                    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000); ok, frame = cap.read()
                    if not ok: raise ValueError('Undecodable licensed source')
                    im = prepare_rgb(crop_roi(frame, region)[0]); images.append(im)
                    rows.append({'chord': chord, 'corpus': name, 'instructor_id': meta['channel_id'], 'group': f'{name}_{hold}',
                        'hold_id': f'{name}_{hold}', 'seconds': seconds, 'roi': region, 'benchmark': 'train'})
                    if sample in (0, 9):
                        tile = im.copy(); cv2.putText(tile, f'{name} {chord} {seconds:.1f}', (2, 15), 0, .4, (255, 0, 0), 1); tiles.append(tile[..., ::-1])
                gallery.append(np.concatenate(tiles, 1))
        finally: cap.release()
    assert len(rows) == 260 and len({r['group'] for r in rows}) == 26
    assert all(n == 10 for n in Counter(r['group'] for r in rows).values())
    np.savez_compressed(target, images=np.stack(images)); save(WORK / 'licensed_expanded_rows.json', rows)
    save(OUT / 'licensed_expanded_sources.json', sources)
    save(OUT / 'licensed_expanded_input_freeze.json', {'inputs_sha256': sha256(target), 'rows_sha256': sha256(WORK / 'licensed_expanded_rows.json'),
        'code_sha256': sha256(__file__), 'fields': len(rows), 'class_counts': dict(Counter(r['chord'] for r in rows)),
        'status': 'Exact first/last crop review required before fitting; provisional teacher/demo labels, not independent expert annotations'})
    cv2.imwrite(str(WORK / 'licensed_expanded_admitted_review.jpg'), np.concatenate([np.concatenate(gallery[i:i+2], 1) for i in range(0, len(gallery), 2)], 0))
    print('Prepared 260 fields / 26 licensed training holds; review before fitting.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('command', nargs='?', default='prepare', choices=('download', 'prepare'))
    {'download': download, 'prepare': prepare}[parser.parse_args().command]()
