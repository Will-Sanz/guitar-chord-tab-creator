"""Estimate neck borders from unoccluded fret-wire spans, excluding hand outlines."""
import cv2
import numpy as np


def wire_bounds(rgb, points, profile):
    u = np.asarray(profile['axis'], float); v = np.array([-u[1], u[0]])
    points = np.asarray(points, float); palm = max(np.linalg.norm(points[5, :2] - points[17, :2]), np.linalg.norm(points[9, :2] - points[0, :2]), 8.)
    found = cv2.createLineSegmentDetector().detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))[0]
    if found is None: return None
    lines = found.reshape(-1, 2, 2); delta = lines[:, 1] - lines[:, 0]; length = np.linalg.norm(delta, axis=1)
    mid = lines.mean(1); along = mid @ u; across = mid @ v; hand = points[5:, :2] @ u
    perpendicular = np.abs(delta @ u) <= .25 * np.maximum(length, 1)
    outside = (along < hand.min() - palm * .05) | (along > hand.max() + palm * .05)
    y0 = profile['origin'][1]; width = profile['width']
    use = perpendicular & outside & (length >= 2) & (across >= y0 - width * .5) & (across <= y0 + width * 1.5)
    groups = []
    for i in np.flatnonzero(use)[np.argsort(along[use])]:
        if not groups or along[i] - np.mean(along[groups[-1]]) > 3: groups.append([i])
        else: groups[-1].append(int(i))
    spans = []
    for ids in groups:
        ys = lines[ids].reshape(-1, 2) @ v; lo, hi = np.quantile(ys, [.03, .97])
        if max(8, palm * .2) <= hi - lo <= palm * 1.8:
            spans.append((float(np.mean(along[ids])), float(lo), float(hi)))
    if len(spans) < 3: return None
    spans = np.array(spans); center = np.median(points[[8, 12, 16, 20], :2], axis=0) @ u
    if np.ptp(spans[:, 0]) < 12: return None
    top = np.polyfit(spans[:, 0], spans[:, 1], 1); bottom = np.polyfit(spans[:, 0], spans[:, 2], 1)
    predicted_width = np.polyval(bottom, center) - np.polyval(top, center)
    residual = np.median(np.abs(np.c_[np.polyval(top, spans[:, 0]), np.polyval(bottom, spans[:, 0])] - spans[:, 1:]))
    if not 8 <= predicted_width <= palm * 1.8 or residual > predicted_width * .2: return None
    return {'axis': u.tolist(), 'top': top.tolist(), 'bottom': bottom.tolist(), 'wires': len(spans), 'residual': float(residual)}


def update_features(features, points, bounds):
    result = features.copy(); u = np.asarray(bounds['axis']); v = np.array([-u[1], u[0]])
    points = np.asarray(points); x = points[:, :2] @ u; top = np.polyval(bounds['top'], x); bottom = np.polyval(bounds['bottom'], x)
    if np.any(bottom - top < 3): raise ValueError('Degenerate neck width')
    xy = result[62:104].reshape(21, 2).copy(); xy[:, 1] = (points[:, :2] @ v - top) / (bottom - top) * 5
    result[62:104] = xy.ravel().clip(-12, 30); result[125:155] = (xy[[4, 8, 12, 16, 20], 1, None] - np.arange(6)[None]).ravel().clip(-12, 12)
    cells = np.array([(f - .5, s) for s in range(6) for f in range(20)])
    d = ((xy[[8, 12, 16, 20], None] - cells[None]) / [.6, .7]) ** 2
    occupancy = (np.exp(-d.sum(2) / 2) * result[104:125][[8, 12, 16, 20], None]).max(0).reshape(6, 20)
    occupancy[:, 0] = 0; result[155:275] = occupancy.ravel()
    assert np.isfinite(result).all()
    return result
