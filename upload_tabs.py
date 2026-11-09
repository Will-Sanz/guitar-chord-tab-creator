"""Uploaded video → timed chord segments and playable reference chord tablature."""
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
from predict import crop_roi
from supervised_model import prepare_rgb, sha256

ROOT = Path(__file__).resolve().parent
CHORDS = ('G', 'C', 'D', 'A', 'E', 'Em', 'Am', 'Dm')
FINGERINGS = dict(zip(CHORDS, ('320003', 'x32010', 'xx0232', 'x02220', '022100', '022000', 'x02210', 'xx0231')))
UNKNOWN = 'unknown'
MAX_SECONDS = 600


class HybridPredictor:
    """Use the frozen leading model without changing any historical source/checkpoint."""
    labels = ('C', 'G', 'D')

    def __init__(self):
        import joint_world_experiment as world
        import joint_graph_experiment as graph
        world.configure('hybrid')
        freeze = json.loads((world.ROOT / 'evaluation_freeze.json').read_text())
        if any(sha256(p) != h for p, h in {**freeze['files'], **freeze['local_assets']}.items()):
            raise ValueError('Frozen model/assets changed; restore the pinned files first')
        graph.assets_check()
        self.encoder = world.Encoder()
        self.state = world.load_state(world.ROOT / 'rbf3.npz')
        self.model_sha256 = sha256(world.ROOT / 'rbf3.npz')
        self.metadata = {'name': 'Full 2D + 3D finger relationships', 'labels': list(self.labels),
                         'model_sha256': self.model_sha256, 'experimental': True}

    def predict_bgr(self, crop):
        import joint_graph_experiment as graph
        x, available = self.encoder.features(prepare_rgb(crop))
        p = graph.predict(x[None], self.state, np.array([available]))
        index = int(graph.calls(p)[0])
        return graph.LABELS[index], float(p[0].max())


def segment_samples(samples, duration, confirmations=2):
    """Confirm stable shapes, backdate to first supporting sample; missing hands clear at once."""
    if not samples or not math.isfinite(duration) or duration <= 0 or confirmations < 1:
        raise ValueError('Expected samples and a positive duration')
    events = [{'start': 0., 'end': duration, 'chord': UNKNOWN}]
    pending, since, count, previous_time = None, 0., 0, -1.
    for sample in samples:
        t, label = sample['seconds'], sample['chord']
        if not math.isfinite(t) or not 0 <= t < duration or t <= previous_time or label not in (*CHORDS, UNKNOWN):
            raise ValueError('Invalid or unordered prediction samples')
        previous_time = t
        if label == events[-1]['chord']:
            pending, count = None, 0
            continue
        if label != pending:
            pending, since, count = label, t, 0
        count += 1
        if label != UNKNOWN and count < confirmations:
            continue
        if since == events[-1]['start']:
            events[-1]['chord'] = label
        else:
            events[-1]['end'] = since
            events.append({'start': since, 'end': duration, 'chord': label})
        pending, count = None, 0
    return events


def analyze_video(path, roi, predictor, progress=lambda value: None, sample_hz=5):
    if not 1 <= sample_hz <= 10:
        raise ValueError('Sampling rate must be between 1 and 10 Hz')
    crop_roi(np.zeros((100, 100, 3), np.uint8), roi)
    cap = cv2.VideoCapture(str(path))
    started = time.perf_counter()
    samples, index, next_time, previous = [], 0, 0., -1.
    try:
        if not cap.isOpened():
            raise ValueError('This file could not be decoded as video. Try an MP4 with H.264 video.')
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not np.isfinite([fps, width, height]).all() or not 0 < fps <= 240 or not 0 < width * height <= 16777216:
            raise ValueError('Unsupported video dimensions or frame rate')
        estimated = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000
            if not math.isfinite(t) or t <= previous:
                t = max(index / fps, previous + 1 / fps)
            if t >= MAX_SECONDS:
                raise ValueError('Video is longer than the 10-minute limit; trim it and upload again')
            previous = t
            if t + 1e-6 >= next_time:
                crop, _ = crop_roi(frame, roi)
                label, score = predictor.predict_bgr(crop)
                if label not in (*predictor.labels, UNKNOWN) or not math.isfinite(score):
                    raise ValueError('Model returned an invalid prediction')
                if cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std() < 2:
                    label = UNKNOWN
                samples.append({'seconds': t, 'chord': label, 'uncalibrated_score': score})
                next_time = t + 1 / sample_hz
                progress(min(.99, (t + 1 / fps) / estimated) if estimated > 0 else 0.)
            index += 1
    finally:
        cap.release()
    if not index:
        raise ValueError('The video contains no decodable frames')
    duration = previous + 1 / fps
    result = {'duration': duration, 'segments': segment_samples(samples, duration),
              'samples': samples, 'model': predictor.metadata, 'roi': list(roi),
              'frames_decoded': index, 'sample_hz': sample_hz,
              'processing_seconds': time.perf_counter() - started,
              'scope': 'Timed reference open-chord shapes. Standard tuning, no capo. Strum pattern and exact voicing are not transcribed.'}
    progress(1.)
    return result


def validate_segments(segments, duration):
    if not isinstance(segments, list) or not 1 <= len(segments) <= 6000 or not math.isfinite(duration) or not 0 < duration <= MAX_SECONDS + 1:
        raise ValueError('Invalid timeline')
    previous = 0.
    for segment in segments:
        start, end, chord = segment['start'], segment['end'], segment['chord']
        if isinstance(start, bool) or isinstance(end, bool) or not np.isfinite([start, end]).all() or abs(start - previous) > .001 or not start < end <= duration + .001 or chord not in (*CHORDS, UNKNOWN):
            raise ValueError('Segments must be contiguous, ordered and use supported chords')
        previous = end
    if abs(previous - duration) > .001:
        raise ValueError('Timeline must cover the whole video')


def tab_text(segments, duration, title='Guitar video'):
    validate_segments(segments, duration)
    title = ' '.join(str(title).split())[:160]
    lines = [title, 'TIMED GUITAR CHORD TAB', 'Standard tuning: E A D G B e (low to high). No capo.',
             'Reference open-chord arrangement; review the estimates before sharing.',
             'Each column is a chord change, not a strum. Follow timestamps for duration.',
             'x = do not play; 0 = open string; ? = unrecognized section. Rhythm is not inferred.', '']
    for offset in range(0, len(segments), 6):
        group = segments[offset:offset + 6]
        lines.append('Time  ' + ''.join(f'{s["start"]:>8.2f}s ' for s in group))
        lines.append('Chord ' + ''.join(f'{s["chord"]:^10}' for s in group))
        lines.append('Hold  ' + ''.join(f'{s["end"] - s["start"]:>8.2f}s ' for s in group))
        for string, position in zip(('e', 'B', 'G', 'D', 'A', 'E'), range(5, -1, -1)):
            lines.append(string + ' | ' + ''.join(f'----{FINGERINGS.get(s["chord"], "??????")[position]}-----' for s in group) + '|')
        lines.append('')
    return '\n'.join(lines) + '\n'
