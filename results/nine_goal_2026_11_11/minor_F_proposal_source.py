"""Additional licensed minor-chord demonstrations and partial/full F variants."""
from collections import Counter
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from guifir_pose import JointEstimator
from joint_graph_experiment import assets_check
from nine_goal_native import native_hand_field
from nine_goal_train import WORK
from predict import crop_roi
from supervised_model import prepare_rgb, sha256
from train_basic_chords import save

OUT = Path('results/nine_goal_2026_11_11')
SPECS = {
    'tamil_Em': ('CSfJj0qCuAY', 'Em', [30, 150], (.64, .45, .995, .995)),
    'tamil_Am': ('VBZp98ndjrQ', 'Am', [30, 70], (.60, .61, .995, .995)),
    'tamil_Dm': ('SKAzRsx7v34', 'Dm', [55, 85], (.60, .61, .995, .995)),
    'tamil_G': ('SCgeaPlWUcw', 'G', [25, 65], (.60, .61, .995, .995)),
    'tamil_C': ('5489voFNwWE', 'C', [80, 130], (.60, .61, .995, .995)),
    'tamil_D': ('Qpnba5BO02g', 'D', [30, 80], (.60, .61, .995, .995)),
    'tamil_F': ('qjsicWTvHYs', 'F', [355, 505], (.50, .57, .94, .995)),
    'guideF5': ('i-hn_O4dODs', 'F', [240, 330], (.20, .12, .90, .995)),
}


def main():
    target = WORK / 'minor_F_inputs.npz'
    if target.exists(): raise FileExistsError('Preserve first minor/F proposal')
    assets_check(); cv2.setNumThreads(1); estimator = JointEstimator(); rows = []; images = []; raw = []; sources = {}; gallery = []
    for name, (identity, chord, starts, region) in SPECS.items():
        metadata = WORK / (name + '.info.json'); meta = json.loads(metadata.read_text()); video = WORK / (name + '.mp4')
        assert meta['id'] == identity and meta.get('license') == 'Creative Commons Attribution license (reuse allowed)'
        expected_person = 'UCwrXscqilnNYGsFdtIP6bIw' if name.startswith('tamil_') else 'UCc9_DXQExN-5JQxtJ0yR2bw'
        assert meta['channel_id'] == expected_person
        sources[name] = {'id': identity, 'url': 'https://www.youtube.com/watch?v=' + identity,
            'creator': meta['channel'], 'title': meta['title'], 'channel_id': meta['channel_id'], 'license': meta['license'],
            'metadata_sha256': sha256(metadata), 'video_sha256': sha256(video), 'chord': chord, 'starts': starts, 'roi': region,
            'changes': 'Temporal sample, crop excluding diagrams, affine hand normalization, resize; RGB prediction only'}
        cap = cv2.VideoCapture(str(video))
        try:
            for hold, start in enumerate(starts):
                tiles = []
                for sample in range(10):
                    seconds = start + sample / 5; cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000); ok, bgr = cap.read()
                    if not ok: raise ValueError('Undecodable licensed field')
                    prepared = prepare_rgb(crop_roi(bgr, region)[0]); field, available = native_hand_field(bgr, region, estimator)
                    images.append(field); raw.append(prepared)
                    rows.append({'chord': chord, 'corpus': 'tamil' if name.startswith('tamil_') else 'guideF',
                        'instructor_id': meta['channel_id'], 'group': f'{name}_{hold}', 'hold_id': f'{name}_{hold}',
                        'source': name, 'seconds': seconds, 'roi': region, 'native_alignment_available': bool(available)})
                    if sample in (0, 9): tiles.extend([prepared, field])
                gallery.append((f'{name} {start}s', tiles))
        finally: cap.release()
    assert len(rows) == len(images) == 160 and Counter(Counter(r['group'] for r in rows).values()) == {10: 16}
    np.savez_compressed(target, images=np.stack(images), raw=np.stack(raw)); save(WORK / 'minor_F_rows.json', rows)
    save(OUT / 'minor_F_freeze.json', {'input_sha256': sha256(target), 'rows_sha256': sha256(WORK / 'minor_F_rows.json'),
        'code_sha256': sha256(__file__), 'native_preprocessor_sha256': sha256('nine_goal_native.py'), 'sources': sources,
        'fields': len(rows), 'holds': 16, 'class_counts': dict(Counter(r['chord'] for r in rows)),
        'label_status': 'Creator demonstrations and provisional visual shape review; first/last input review required before admission',
        'admitted': False, 'final_test_opened': False})
    for page in range(2):
        sheet = Image.new('RGB', (4 * 224, 8 * 246), 'white'); draw = ImageDraw.Draw(sheet)
        for row, (title, tiles) in enumerate(gallery[page * 8:(page + 1) * 8]):
            draw.text((3, row * 246 + 3), title + ' original/normalized first; original/normalized last', fill='black')
            for col, tile in enumerate(tiles): sheet.paste(Image.fromarray(tile), (col * 224, row * 246 + 20))
        sheet.save(WORK / f'minor_F_review_{page}.jpg')
    print('Prepared160fields/16holds; review both pages before fitting', flush=True)


if __name__ == '__main__': main()
