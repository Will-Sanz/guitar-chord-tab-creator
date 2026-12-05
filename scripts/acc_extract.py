"""Extract labeled training frames with fretting-hand boxes from lesson chapters.

For every segment in results/accuracy_2026_11_19/train_segments.json, sample one
frame per STEP seconds (skipping the first 15% of the chapter, where teachers
usually talk before forming the shape), detect hands with MediaPipe, and keep
the fretting hand: by default the hand whose centre is furthest toward the
headstock side ("right" unless the video says "side": "left"). Frames without a
plausible hand are dropped. Frames are saved as 960-px JPEGs with the hand box,
so training can draw randomized user-like crops around the hand.
"""
import json
import sys
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np

SPEC = Path('results/accuracy_2026_11_19/train_segments.json')
VIDEOS = Path('scratch/acc19/videos')
OUT = Path('scratch/acc19/frames')
STEP = 1.0
WIDTH = 960


def fretting_hand(hands, side):
    boxes = []
    for lm in hands.multi_hand_landmarks or []:
        xy = np.array([(p.x, p.y) for p in lm.landmark])
        x0, y0 = xy.min(0); x1, y1 = xy.max(0)
        boxes.append((x0, y0, x1, y1))
    if not boxes:
        return None
    key = (lambda b: (b[0] + b[2])) if side == 'right' else (lambda b: -(b[0] + b[2]))
    box = max(boxes, key=key)
    if len(boxes) == 1:
        cx = (box[0] + box[2]) / 2
        # a lone hand on the strumming side of a wide shot is usually the picking hand
        if (box[2] - box[0]) < .2 and ((side == 'right' and cx < .35) or (side == 'left' and cx > .65)):
            return None
    return [float(v) for v in box]


def main(only=None):
    spec = json.loads(SPEC.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    index_path = OUT / 'index.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else []
    done = {r['video'] for r in index}
    detector = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=4, min_detection_confidence=.5)
    for vid, item in spec.items():
        if (only and vid not in only) or vid in done:
            continue
        cap = cv2.VideoCapture(str(VIDEOS / f'{vid}.mp4'))
        kept = total = 0
        for s, (a, b, chord) in enumerate(item['segments']):
            t = a + .15 * (b - a)
            while t < b - .5:
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
                ok, frame = cap.read()
                total += 1
                if ok:
                    h, w = frame.shape[:2]
                    frame = cv2.resize(frame, (WIDTH, round(WIDTH * h / w)), interpolation=cv2.INTER_AREA)
                    box = fretting_hand(detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), item.get('side', 'right'))
                    if box:
                        name = f'{vid}_{s}_{t:07.1f}.jpg'
                        cv2.imwrite(str(OUT / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                        index.append({'file': name, 'video': vid, 'performer': item['performer'], 'segment': s,
                                      'chord': chord, 'time': round(t, 2), 'hand_box': box})
                        kept += 1
                t += STEP
        cap.release()
        print(vid, item['performer'], f'{kept}/{total}', flush=True)
        index_path.write_text(json.dumps(index))


if __name__ == '__main__':
    main(set(sys.argv[1:]) or None)
