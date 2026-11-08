"""Opt-in TA experiment inference: cropped video or camera, latest frame, one Hz."""
import argparse
import json
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np
from chord_geometry import mediapipe_points, semantic_features
from supervised_model import LABELS, normalized, prepare_rgb, sha256
from ta_chords_experiment import VARIANTS, probabilities, variant_features


class RelationshipPredictor:
    def __init__(self, checkpoint, backbone=None, pose=None):
        with np.load(checkpoint, allow_pickle=False) as a:
            self.state = {k: a[k] for k in ('mean', 'std', 'weight', 'bias')}
            self.metadata = json.loads(str(a['metadata']))
        self.variant = self.metadata['variant']; size = self.state['mean'].size
        if self.variant not in VARIANTS or self.metadata['labels'] != list(LABELS) or self.state['weight'].shape != (3, size) or self.state['std'].shape != (size,) or self.state['bias'].shape != (3,):
            raise ValueError('Unsupported relationship checkpoint')
        if any(not np.isfinite(v).all() for v in self.state.values()) or np.any(self.state['std'] <= 0):
            raise ValueError('Invalid classifier weights')
        self.rgb, self.pose, self.detector = None, None, None
        self.needs_rgb = self.variant.endswith('rgb') or self.variant == 'rgb_unet'
        self.needs_unet = self.variant.startswith('unet') or self.variant == 'rgb_unet'
        if self.needs_rgb:
            import torch
            from supervised_train import pretrained
            torch.set_num_threads(4)
            if not backbone or sha256(backbone) != self.metadata['feature_dependencies']['rgb']['weights_sha256']:
                raise ValueError('Expected the fitted ImageNet backbone')
            self.rgb = pretrained(backbone)
        if self.needs_unet:
            import torch
            from hand_unet import PosePredictor
            torch.set_num_threads(4)
            if not pose or sha256(pose) != self.metadata['feature_dependencies']['unet']['pose_sha256']:
                raise ValueError('Expected the fitted U-Net pose checkpoint')
            self.pose = PosePredictor(pose)
        if not self.needs_rgb and not self.needs_unet:
            from vision import make_detector
            if sha256('models/hand_landmarker.task') != self.metadata['feature_dependencies']['mp']['detector_sha256']:
                raise ValueError('MediaPipe asset identity changed')
            self.detector = make_detector()

    def predict_rgb(self, rgb):
        if rgb.shape != (224, 224, 3) or rgb.dtype != np.uint8:
            raise ValueError('Expected preprocessed 224×224 uint8 RGB')
        features = {}
        if self.rgb is not None:
            import torch
            with torch.inference_mode():
                features['rgb'] = self.rgb.features(torch.from_numpy(normalized(rgb[None]))).mean((2, 3)).numpy()
        if self.pose is not None:
            features['unet'] = semantic_features(self.pose.predict_rgb(rgb), rgb)[None]
        if self.detector is not None:
            features['mp'] = semantic_features(mediapipe_points(rgb, self.detector), rgb)[None]
        x, available = variant_features(features, self.variant)
        p = probabilities(x, self.state)[0]
        return LABELS[int(p.argmax())] if available[0] else 'unknown', p

    def predict_bgr(self, bgr):
        return self.predict_rgb(prepare_rgb(bgr))

    def close(self):
        if self.detector is not None:
            self.detector.close()


def put_latest(buffer, value):
    try:
        buffer.put_nowait(value)
    except queue.Full:
        try:
            buffer.get_nowait()
        except queue.Empty:
            pass
        buffer.put_nowait(value)


def capture(source, buffer, stop, done, paced):
    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            put_latest(buffer, RuntimeError('Cannot open capture source'))
            return
        fps = cap.get(cv2.CAP_PROP_FPS)
        if paced and (not np.isfinite(fps) or fps <= 0):
            put_latest(buffer, RuntimeError('Video has no valid frame rate'))
            return
        start, index = time.perf_counter(), 0
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            pts = index / fps if paced else None
            if paced and stop.wait(max(0., start + pts - time.perf_counter())):
                break
            put_latest(buffer, (index, time.perf_counter(), pts, frame))
            index += 1
    finally:
        cap.release(); done.set()


def run(args, predictor_factory=RelationshipPredictor):
    if args.seconds is not None and args.seconds <= 0:
        raise ValueError('Duration must be positive')
    x0, y0, x1, y1 = args.roi
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError('ROI must be inside the frame')
    started = time.perf_counter()
    model = predictor_factory(args.model, args.backbone, args.pose)
    model.predict_rgb(np.zeros((224, 224, 3), np.uint8))
    startup = time.perf_counter() - started
    buffer, stop, done = queue.Queue(maxsize=1), threading.Event(), threading.Event()
    source = args.video if args.video is not None else args.camera
    thread = threading.Thread(target=capture, args=(source, buffer, stop, done, args.video is not None), daemon=True)
    stream = Path(args.output).open('x') if args.output else None
    reports = []; thread.start(); start = time.perf_counter(); deadline = start
    try:
        while args.seconds is None or time.perf_counter() - start < args.seconds:
            if stop.wait(max(0., deadline - time.perf_counter())):
                break
            try:
                item = buffer.get(timeout=.5 if not done.is_set() else .01)
            except queue.Empty:
                if done.is_set():
                    break
                deadline = max(deadline + 1., time.perf_counter())
                continue
            if isinstance(item, Exception):
                raise item
            index, captured, pts, frame = item; h, w = frame.shape[:2]
            crop = frame[int(y0*h):int(y1*h), int(x0*w):int(x1*w)]
            if not crop.size:
                raise ValueError('ROI is empty at this resolution')
            begin = time.perf_counter(); label, p = model.predict_bgr(crop); end = time.perf_counter()
            row = {'frame': index, 'video_seconds': pts, 'elapsed_seconds': end - start,
                'chord': label, 'uncalibrated_scores': dict(zip(LABELS, map(float, p))),
                'preprocess_and_inference_ms': 1000*(end-begin), 'capture_to_decision_ms': 1000*(end-captured),
                'frame_age_before_inference_ms': 1000*(begin-captured), 'startup_seconds': startup}
            reports.append(row); line = json.dumps(row, allow_nan=False)
            if stream:
                stream.write(line + '\n'); stream.flush()
            print(line, flush=True)
            deadline = max(deadline + 1., end)
    finally:
        stop.set(); thread.join(timeout=5); model.close()
        if stream:
            stream.close()
    return reports


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--video'); source.add_argument('--camera', type=int)
    p.add_argument('--model', required=True); p.add_argument('--backbone'); p.add_argument('--pose')
    p.add_argument('--roi', type=float, nargs=4, default=(0, 0, 1, 1)); p.add_argument('--seconds', type=float); p.add_argument('--output')
    run(p.parse_args())
