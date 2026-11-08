"""Finger relationships and grayscale line fitting; no Canny image descriptor."""
import cv2
import numpy as np

TIPS = (4, 8, 12, 16, 20)
SEMANTIC_SIZE = 62
LINE_SIZE = 13


def affine_view(rgb, angle, shrink, shift):
    """Rotate/translate while retaining the complete input field, including corners."""
    h, w = rgb.shape[:2]
    if h != w or h < 2 or not np.isfinite([angle, shrink, *shift]).all() or not 0 < shrink <= 1 or np.max(np.abs(shift)) > 1:
        raise ValueError('Expected square image and bounded affine parameters')
    center = (w - 1) / 2
    a = np.deg2rad(angle)
    scale = shrink / (abs(np.cos(a)) + abs(np.sin(a)))
    matrix = cv2.getRotationMatrix2D((center, center), angle, scale)
    extent = center * shrink
    margin = center - extent
    matrix[:, 2] += np.asarray(shift) * margin
    return cv2.warpAffine(rgb, matrix, (w, h), borderValue=(124, 116, 104)), matrix


def transform_points(points, matrix):
    return np.c_[np.asarray(points), np.ones(len(points))] @ np.asarray(matrix).T


def finger_features(points):
    p = np.asarray(points, dtype=np.float32)
    if p.shape != (21, 2) or not np.isfinite(p).all():
        raise ValueError('Expected 21 finite xy joints')
    p = p - p[0]
    scale = float(np.linalg.norm(p[9]))
    if scale < 1e-3:
        raise ValueError('Degenerate palm')
    y = p[9] / scale
    x = np.array([y[1], -y[0]])
    if np.dot(x, p[5] - p[17]) < 0:
        x = -x
    aligned = np.c_[p @ x, p @ y] / scale
    bends = []
    for start in (1, 5, 9, 13, 17):
        for j in (start + 1, start + 2):
            u, v = p[j - 1] - p[j], p[j + 1] - p[j]
            bends.append(float(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-6)))
    distances = [np.linalg.norm(p[a] - p[b]) / scale for i, a in enumerate(TIPS) for b in TIPS[i + 1:]]
    return np.clip(np.r_[aligned.ravel(), bends, distances], -8, 8).astype(np.float32)


def fit_line_axis(rgb):
    """Robust dominant long-line orientation; not an annotated fretboard detector."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return None
    segments = lines.reshape(-1, 2, 2)
    delta = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    keep = lengths >= max(rgb.shape[:2]) * .10
    delta, lengths = delta[keep], lengths[keep]
    if len(delta) < 3:
        return None
    angles = np.arctan2(delta[:, 1], delta[:, 0]) % np.pi
    distance = np.abs((angles[:, None] - angles[None, :] + np.pi / 2) % np.pi - np.pi / 2)
    support = distance < np.deg2rad(12)
    best = int((support @ lengths).argmax())
    group = support[best]
    if group.sum() < 3:
        return None
    z = np.sum(lengths[group] * np.exp(2j * angles[group]))
    angle = np.angle(z) / 2
    axis = np.array([np.cos(angle), np.sin(angle)], np.float32)
    return axis, float(lengths[group].sum() / lengths.sum())


def line_features(points, rgb):
    result = fit_line_axis(rgb)
    if result is None:
        return np.zeros(LINE_SIZE, np.float32)
    axis, quality = result
    p = np.asarray(points) - points[0]
    scale = max(float(np.linalg.norm(p[9])), 1e-3)
    cross = np.array([-axis[1], axis[0]])
    tips = np.c_[p[list(TIPS)] @ axis, p[list(TIPS)] @ cross] / scale
    palm = np.array([p[9] @ axis, p[9] @ cross]) / scale
    return np.r_[np.clip(tips.ravel(), -8, 8), palm, quality].astype(np.float32)


def semantic_features(points, rgb):
    if points is None:
        return np.zeros(SEMANTIC_SIZE + LINE_SIZE + 1, np.float32)
    try:
        return np.r_[finger_features(points), line_features(points, rgb), 1].astype(np.float32)
    except ValueError:
        return np.zeros(SEMANTIC_SIZE + LINE_SIZE + 1, np.float32)


def mediapipe_points(rgb, detector):
    import mediapipe as mp
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not result.hand_landmarks:
        return None
    hands = [np.array([[p.x, p.y] for p in hand], np.float32) for hand in result.hand_landmarks]
    # shortcut: user supplies a fretting-hand crop; largest-hand selection is unverified in wide scenes.
    points = max(hands, key=lambda p: float(np.prod(p.max(0) - p.min(0))))
    return points * np.array(rgb.shape[1::-1])
