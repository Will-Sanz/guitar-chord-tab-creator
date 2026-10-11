"""Shared hand extraction for both image evaluation and real video inference."""
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
from core import normalize_landmarks, edge_features

MODEL = Path(__file__).resolve().parent/'models/hand_landmarker.task'


def make_detector(video=False):
    if not MODEL.exists():
        raise FileNotFoundError('Missing hand model. Run: python scripts/download_model.py')
    mode = mp.tasks.vision.RunningMode.VIDEO if video else mp.tasks.vision.RunningMode.IMAGE
    return mp.tasks.vision.HandLandmarker.create_from_options(
        mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
            running_mode=mode, num_hands=2))


def features(frame, detector, timestamp_ms=None, roi=None):
    h,w = frame.shape[:2]
    x0,y0,x1,y1 = roi or (0.0,0.0,1.0,1.0)
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError('ROI must be x0 y0 x1 y1, normalized to [0,1]')
    left,top,right,bottom = int(x0*w),int(y0*h),int(x1*w),int(y1*h)
    crop = frame[top:bottom,left:right]
    if crop.size == 0:
        raise ValueError('ROI is empty')
    rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(image) if timestamp_ms is None else detector.detect_for_video(image, timestamp_ms)
    if not result.hand_landmarks:
        return None
    # shortcut: select largest detected hand within user ROI; add guitar-aware selection for unconstrained scenes.
    def area(hand):
        a=np.array([[p.x,p.y] for p in hand]); return float(np.prod(a.max(0)-a.min(0)))
    hand = max(result.hand_landmarks,key=area)
    points = np.array([[p.x,p.y,p.z] for p in hand], dtype=np.float32)
    # Convert image-normalized coordinates to isotropic units before geometry.
    isotropic = points.copy(); isotropic[:,1] *= crop.shape[0]/crop.shape[1]
    try:
        landmark = normalize_landmarks(isotropic)
        edges, edge_map = edge_features(crop, points)
    except ValueError:
        return None
    display = points[:,:2]*[crop.shape[1],crop.shape[0]]+[left,top]
    return landmark, edges, display.astype(int), edge_map
