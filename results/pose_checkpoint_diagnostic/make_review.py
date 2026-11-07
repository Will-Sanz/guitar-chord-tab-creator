"""Render saved pose outputs only; never load a model or alter experiment inputs."""
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / 'scratch/pose_checkpoint_diagnostic'
DEST = WORK / 'overlays'
GREEN = (55, 235, 120)
PURPLE = (216, 110, 255)
YELLOW = (255, 224, 55)
BG = (22, 25, 30)
TEXT = (240, 242, 245)
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
         (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(name):
    return json.loads((HERE / name).read_text())


def font(size):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', size)


def main():
    spec = importlib.util.spec_from_file_location('frozen_pose_geometry', HERE / 'run.py')
    geometry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geometry)  # imports helpers only; __main__ stages are not called
    procedure = read('procedure.json')
    refs = {r['id']: r for r in read('references_frozen.json')}
    unet = {r['id']: r for r in read('unet_predictions.json')['predictions']}
    mp = {r['id']: r for r in read('mediapipe_predictions.json')['predictions']['448']}
    frozen = read('frozen_inputs.json')
    rows = procedure['frames']
    assert len(rows) == 24 and {r['id'] for r in rows} == set(refs) == set(unet) == set(mp)
    pinned = [HERE / n for n in ('procedure.json', 'references_frozen.json', 'frozen_inputs.json',
                                'unet_predictions.json', 'mediapipe_predictions.json', 'metrics.json',
                                'point_errors.json')]
    for r in frozen['inputs']:
        for size in (112, 448):
            p = WORK / 'crops' / f"{r['id']}_{size}.png"
            assert sha(p) == r[f'input_{size}_sha256']
            pinned.append(p)
    before = {p: sha(p) for p in pinned}
    assert not DEST.exists(), 'Choose a fresh output directory; review images are never overwritten'
    DEST.mkdir()
    images = {}

    def panels(row, size):
        ident = row['id']
        base = Image.open(WORK / 'crops' / f'{ident}_448.png').convert('RGB')
        assert base.size == (448, 448)
        affine = geometry.matrix(refs[ident]['hand_bbox'], 448)
        inv = cv2.invertAffineTransform(affine)
        values = [(int(k), v) for k, v in refs[ident]['points'].items() if v is not None]
        result = []
        for method in ('refs', 'unet', 'mp'):
            image = base.resize((size, size), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(image)
            raw = None if method == 'refs' else (unet if method == 'unet' else mp)[ident]['points']
            points = values if method == 'refs' else ([] if raw is None else list(enumerate(raw)))
            if raw is not None:
                assert np.asarray(raw).shape == (21, 2) and np.isfinite(raw).all()
            if points:
                xy = np.array([p for _, p in points], dtype=float)
                mapped = geometry.transform(xy, affine)
                assert np.allclose(geometry.transform(mapped, inv), xy, atol=1e-9)
                display = mapped * size / 448
                # Display mapping must equal direct application of the same crop at display size.
                assert np.allclose(display, geometry.transform(xy, geometry.matrix(refs[ident]['hand_bbox'], size)))
                indexed = {k: tuple(v) for (k, _), v in zip(points, display)}
                if method != 'refs':
                    for a, b in EDGES:
                        draw.line([indexed[a], indexed[b]], fill=PURPLE, width=2)
                for joint, position in indexed.items():
                    x, y = position
                    color = YELLOW if joint == 4 else (GREEN if method == 'refs' else PURPLE)
                    radius = 4 if method == 'refs' else 3
                    draw.ellipse([x-radius, y-radius, x+radius, y+radius], fill=color, outline=(15, 15, 15), width=1)
                    if method == 'refs' or joint in (0, 4, 8, 12, 16, 20):
                        draw.text((x+5, y-8), str(joint), font=font(12), fill=color,
                                  stroke_width=1, stroke_fill=(0, 0, 0))
            elif method == 'mp':
                draw.rectangle([8, size//2-17, size-8, size//2+17], fill=BG)
                draw.text((size//2, size//2), 'NO DETECTION', font=font(18), fill=YELLOW, anchor='mm')
            result.append(image)
        return result

    def sheet(group_rows, size, title):
        margin, gap, header, row_label, footer = 12, 12, 74, 26, 47
        width = margin*2 + size*3 + gap*2
        height = header + len(group_rows)*(size+row_label+gap) + footer
        canvas = Image.new('RGB', (width, height), BG)
        draw = ImageDraw.Draw(canvas)
        draw.text((margin, 9), title, font=font(20), fill=TEXT)
        for col, label in enumerate(('Visible AI references only', 'Frozen UNet: all 21 unmasked', 'MediaPipe 448: all 21')):
            draw.text((margin+col*(size+gap), 44), label, font=font(14), fill=TEXT)
        for index, row in enumerate(group_rows):
            y = header + index*(size+row_label+gap)
            draw.text((margin, y), f"{row['id']} | chord {row['chord']} | {row['seconds']:.2f} s", font=font(15), fill=TEXT)
            for col, panel in enumerate(panels(row, size)):
                canvas.paste(panel, (margin+col*(size+gap), y+row_label))
        draw.text((margin, height-40), 'Provisional AI references; not chord accuracy', font=font(16), fill=TEXT)
        draw.text((margin, height-20), 'Same frozen hand crop in every column. Yellow: thumb tip 4. Missing references stay hidden.', font=font(12), fill=TEXT)
        assert canvas.size == (width, height)
        return canvas

    for row in rows:
        ident = row['id']
        image = sheet([row], 320, 'Saved pose predictions - visual review')
        assert image.width == 1008
        image.save(DEST / f'{ident}_3panel.png')
        images[ident] = image.size
    for creator in sorted({r['creator_group'] for r in rows}):
        group = [r for r in rows if r['creator_group'] == creator]
        assert len(group) == 6
        image = sheet(group, 256, creator.replace('_', ' ').title())
        assert image.size == (816, 1885)
        image.save(DEST / f'{creator}_contact_sheet.png')
    assert len(images) == 24 and len(list(DEST.glob('*_3panel.png'))) == 24
    assert len(list(DEST.glob('*_contact_sheet.png'))) == 4
    assert before == {p: sha(p) for p in pinned}, 'Frozen input or saved result changed'
    print(json.dumps({'frames_rendered': len(images), 'contact_sheets': 4,
                      'f039_preview': str(DEST/'f039_3panel.png'),
                      'frozen_inputs_and_saved_results_unchanged': True,
                      'models_executed': False}, indent=2))


if __name__ == '__main__':
    main()
