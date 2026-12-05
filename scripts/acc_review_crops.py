"""Review sheet: 12 evenly spaced hand crops per labelled training segment.

Usage: python scripts/acc_review_crops.py VIDEO_ID [VIDEO_ID ...]
Writes scratch/acc19/sheets/review_<id>.jpg, one row per segment.
"""
import json
import sys
from pathlib import Path
import cv2
import numpy as np

FRAMES = Path('scratch/acc19/frames')
index = json.loads((FRAMES / 'index.json').read_text())
T = 110
for vid in sys.argv[1:]:
    rows = []
    segs = sorted({r['segment'] for r in index if r['video'] == vid})
    for s in segs:
        items = [r for r in index if r['video'] == vid and r['segment'] == s]
        pick = [items[int(i)] for i in np.linspace(0, len(items) - 1, min(12, len(items)))]
        tiles = []
        for r in pick:
            f = cv2.imread(str(FRAMES / r['file'])); H, W = f.shape[:2]
            x0, y0, x1, y1 = r['hand_box']
            cx, cy = (x0 + x1) / 2 * W, (y0 + y1) / 2 * H
            sz = max((x1 - x0) * W, (y1 - y0) * H) * 1.6
            c = f[int(max(0, cy - sz / 2)):int(cy + sz / 2), int(max(0, cx - sz / 2)):int(cx + sz / 2)]
            t = cv2.resize(c, (T, T)) if c.size else np.zeros((T, T, 3), np.uint8)
            cv2.putText(t, f'{r["time"]:.0f}', (2, 12), 0, .4, (0, 255, 255), 1)
            tiles.append(t)
        while len(tiles) < 12:
            tiles.append(np.zeros((T, T, 3), np.uint8))
        label = np.zeros((T, 60, 3), np.uint8)
        cv2.putText(label, f'{s}', (2, 30), 0, .6, (255, 255, 255), 1)
        cv2.putText(label, items[0]['chord'], (2, 60), 0, .7, (0, 255, 0), 2)
        cv2.putText(label, str(len(items)), (2, 90), 0, .5, (255, 255, 255), 1)
        rows.append(np.concatenate([label] + tiles, 1))
    out = f'scratch/acc19/sheets/review_{vid}.jpg'
    cv2.imwrite(out, np.concatenate(rows))
    print(out)
