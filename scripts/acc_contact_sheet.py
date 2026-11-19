"""Contact sheets for labeling chord windows in downloaded lesson videos.

Usage: python scripts/acc_contact_sheet.py VIDEO START END [STEP] [OUT] [--roi x0,y0,x1,y1]
Tiles frames from START..END seconds every STEP seconds, stamped with the time.
With --roi the crop that the model would see is drawn as a green box.
"""
import sys
from pathlib import Path
import cv2
import numpy as np


def sheet(video, start, end, step=2., out=None, roi=None, width=320, cols=5):
    cap = cv2.VideoCapture(str(video))
    tiles, t = [], start
    while t <= end:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if ok:
            h, w = frame.shape[:2]
            if roi:
                x0, y0, x1, y1 = roi
                cv2.rectangle(frame, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (0, 255, 0), 4)
            tile = cv2.resize(frame, (width, int(width * h / w)))
            cv2.putText(tile, f'{t:.1f}', (4, 20), 0, .6, (0, 0, 0), 3)
            cv2.putText(tile, f'{t:.1f}', (4, 20), 0, .6, (255, 255, 255), 1)
            tiles.append(tile)
        t += step
    cap.release()
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.concatenate([np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)])
    out = out or f'scratch/acc19/sheets/{Path(video).stem}_{int(start)}.jpg'
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), grid, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return out


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--roi')]
    roi = None
    if '--roi' in sys.argv:
        roi = tuple(float(v) for v in sys.argv[sys.argv.index('--roi') + 1].split(','))
        args.remove(sys.argv[sys.argv.index('--roi') + 1])
    video, start, end = args[0], float(args[1]), float(args[2])
    step = float(args[3]) if len(args) > 3 else 2.
    print(sheet(video, start, end, step, args[4] if len(args) > 4 else None, roi))
