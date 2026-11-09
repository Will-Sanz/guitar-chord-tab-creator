"""Prepare the predeclared 16-hold teaching benchmark without model inference."""
import json
from pathlib import Path
import cv2
import numpy as np
from predict import crop_roi
from supervised_model import prepare_rgb, sha256
from train_basic_chords import save

WORK = Path('scratch/eight_chord_instructor_20261109')
SOURCE = Path('scratch/eight_chord_tutorials_20261109')
HOLDS = {'C': (86, 394), 'A': (126, 403), 'G': (161, 416), 'E': (196, 426),
         'D': (236, 433), 'Am': (310, 446), 'Em': (337, 451), 'Dm': (370, 458)}
ROI = (.44, .35, .90, .99)


def main():
    if WORK.exists():
        raise FileExistsError('Preserve the fresh-instructor preparation')
    cap = cv2.VideoCapture(str(SOURCE / 'swift.webm'))
    rows, images = [], []
    try:
        if not cap.isOpened():
            raise ValueError('The new instructor video is not decodable')
        for chord, starts in HOLDS.items():
            for hold, start in enumerate(starts):
                for fraction in (1 / 3, 2 / 3):
                    seconds = start + fraction
                    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000); ok, frame = cap.read()
                    if not ok:
                        raise ValueError('Could not decode an intended teaching hold')
                    crop, _ = crop_roi(frame, ROI)
                    image = prepare_rgb(crop)
                    images.append(image)
                    import hashlib
                    rows.append({'chord': chord, 'hold_id': f'swift_{chord}_{hold}', 'seconds': seconds,
                         'source_group': 'swiftlessons', 'roi': list(ROI),
                         'input_sha256': hashlib.sha256(image.tobytes()).hexdigest()})
    finally:
        cap.release()
    assert len(rows) == 32 and len({r['hold_id'] for r in rows}) == 16
    WORK.mkdir()
    np.savez_compressed(WORK / 'inputs.npz', images=np.stack(images))
    save(WORK / 'rows.json', rows)
    save(WORK / 'receipt.json', {'source': 'https://www.youtube.com/watch?v=lmWfHQpDKo0',
         'video_sha256': sha256(SOURCE / 'swift.webm'), 'captions_sha256': sha256(SOURCE / 'swift.en.vtt'),
         'inputs_sha256': sha256(WORK / 'inputs.npz'), 'rows_sha256': sha256(WORK / 'rows.json'),
         'protocol_sha256': sha256('results/eight_chord_broad_2026_11_09/NEW_INSTRUCTOR_PROTOCOL.md'),
         'prepared_without_model_inference': True, 'frames': 32, 'holds': 16, 'known_instructors': 1,
         'limits': 'Two holds per chord, one correlated source, provisional teaching labels; no human contact/voicing verification.'})
    print('Fresh instructor: 16 declared holds / 32 frames prepared without scoring.')


if __name__ == '__main__':
    main()
