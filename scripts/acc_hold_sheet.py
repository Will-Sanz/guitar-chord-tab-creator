"""Show the exact model-visible crops for proposed evaluation holds.

Usage: python scripts/acc_hold_sheet.py SPEC.json SOURCE [OUT]
Each hold row shows frames 0, 2 and 4 of its five-frame window after the same
ROI crop and aspect-preserving 224-px preprocessing used for scoring.
"""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from accuracy_eval import sample_hold

spec_path, source = sys.argv[1], sys.argv[2]
item = json.loads(Path(spec_path).read_text())[source]
video = Path(item.get('dir', 'scratch/acc19/videos')) / item['video']
cap = cv2.VideoCapture(str(video))
rows = []
for hold in item['holds']:
    chord, start = hold[:2]
    roi = tuple(hold[2] if len(hold) > 2 else item.get('rois', {}).get(chord, item.get('roi')))
    ims = sample_hold(cap, float(start), roi)
    row = np.concatenate([ims[0], ims[2], ims[4]], 1)[..., ::-1].copy()
    cv2.putText(row, f'{chord} {start}', (4, 18), 0, .6, (0, 0, 0), 3)
    cv2.putText(row, f'{chord} {start}', (4, 18), 0, .6, (0, 255, 255), 1)
    rows.append(row)
cols = 2
while len(rows) % cols:
    rows.append(np.zeros_like(rows[0]))
grid = np.concatenate([np.concatenate(rows[i:i + cols], 1) for i in range(0, len(rows), cols)])
out = sys.argv[3] if len(sys.argv) > 3 else f'scratch/acc19/sheets/holds_{source}.jpg'
cv2.imwrite(out, grid)
print(out)
