"""Calibrated board-plane geometry; a visible fingertip is not a verified press."""
from dataclasses import dataclass

import cv2
import numpy as np


def fret_position(number):
    return 1 - 2 ** (-np.asarray(number, dtype=float) / 12)


@dataclass
class BoardCalibration:
    # Six actual string centers, low E first, each at nut and the numbered far fret.
    intersections: np.ndarray
    far_fret: int

    def __post_init__(self):
        self.intersections = np.asarray(self.intersections, np.float32)
        if self.intersections.shape != (6, 2, 2) or not np.isfinite(self.intersections).all():
            raise ValueError('Expected six measured string centers at nut and a numbered fret')
        self.corners = self.intersections[[0, 5, 5, 0], [0, 0, 1, 1]]
        if (not np.isfinite(self.corners).all()
                or type(self.far_fret) is not int or not 1 <= self.far_fret <= 12
                or not cv2.isContourConvex(self.corners) or abs(cv2.contourArea(self.corners)) < 16):
            raise ValueError('Expected four convex, numbered outer-string intersections')
        end = float(fret_position(self.far_fret))
        target = np.float32([[0, 0], [0, 5], [end, 5], [end, 0]])
        self.to_board = cv2.getPerspectiveTransform(self.corners, target)
        self.to_image = np.linalg.inv(self.to_board)
        if not np.isfinite(self.to_image).all():
            raise ValueError('Degenerate board calibration')
        self.board_lines = self.project(self.intersections.reshape(-1, 2), self.to_board).reshape(6, 2, 2)
        if np.any(np.diff(self.board_lines[:, :, 1], axis=0) <= 0):
            raise ValueError('Strings must have consistent physical low-E to high-E ordering')
        self.slopes = (self.board_lines[:, 1, 1] - self.board_lines[:, 0, 1]) / end
        self.offsets = self.board_lines[:, 0, 1]

    @staticmethod
    def project(points, matrix):
        points = np.asarray(points, float).reshape(-1, 2)
        if not np.isfinite(points).all():
            raise ValueError('Nonfinite points')
        q = np.c_[points, np.ones(len(points))] @ matrix.T
        if np.any(np.abs(q[:, 2]) < 1e-8):
            raise ValueError('Points cross the projective horizon')
        return q[:, :2] / q[:, 2:]

    def candidates(self, point, radius_px=2):
        """Conservative image-square uncertainty, without assigning contact or pressure."""
        p = np.asarray(point, float)
        if p.shape != (2,) or not np.isfinite(p).all() or not np.isfinite(radius_px) or radius_px < 0:
            raise ValueError('Expected finite point and nonnegative uncertainty')
        square = p + np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) * radius_px
        homogeneous = np.c_[square, np.ones(4)] @ self.to_board.T
        if np.min(homogeneous[:, 2]) <= 0 <= np.max(homogeneous[:, 2]):
            raise ValueError('Uncertainty crosses projective horizon')
        q = self.project(square, self.to_board)
        lo, hi = q.min(0), q.max(0)
        centers = q[:, :1] * self.slopes + self.offsets
        boundaries = (centers[:, 1:] + centers[:, :-1]) / 2
        boundaries = np.c_[centers[:, 0] - (centers[:, 1] - centers[:, 0]) / 2, boundaries,
                           centers[:, -1] + (centers[:, -1] - centers[:, -2]) / 2]
        strings = [s for s in range(6) if np.min(q[:, 1] - boundaries[:, s + 1]) <= 0
                   and np.max(q[:, 1] - boundaries[:, s]) >= 0]
        wires = fret_position(np.arange(self.far_fret + 1))
        frets = [n for n in range(1, self.far_fret + 1) if lo[0] <= wires[n] and hi[0] >= wires[n - 1]]
        cells = [[s, f] for s in strings for f in frets]
        outside = (lo[0] < 0 or hi[0] > wires[-1] or np.min(q[:, 1] - boundaries[:, 0]) < 0
                   or np.max(q[:, 1] - boundaries[:, -1]) > 0)
        return {'board_xy': self.project([p], self.to_board)[0].tolist(), 'cells': cells,
                'status': 'candidate' if len(cells) == 1 and not outside else 'ambiguous' if cells else 'outside',
                'outside_calibrated_area': bool(outside), 'contact_verified': False}


def decode_verified_contacts(contacts):
    """Positive-contact diagnostic only; absence never means open or muted."""
    cells = set()
    for c in contacts:
        if c.get('contact_verified') is not True or c.get('status') != 'candidate' or len(c.get('cells', [])) != 1:
            return 'unknown'
        s, f = c['cells'][0]
        if type(s) is not int or type(f) is not int or not 0 <= s < 6 or not 1 <= f <= 12:
            raise ValueError('Invalid physical contact')
        cells.add((s, f))
    templates = {'C': ({(1, 3), (2, 2), (4, 1)}, set()),
                 'D': ({(3, 2), (4, 3), (5, 2)}, set()),
                 'G': ({(0, 3), (1, 2), (5, 3)}, {(4, 3)})}
    matches = [name for name, (required, optional) in templates.items()
               if required <= cells <= required | optional]
    return matches[0] if len(matches) == 1 else 'unknown'


def track_board(reference_gray, current_gray, calibration, reference_polygon):
    """Track a marked, unoccluded board region; fail closed on weak evidence."""
    if (reference_gray.dtype != np.uint8 or current_gray.dtype != np.uint8 or reference_gray.ndim != 2
            or current_gray.shape != reference_gray.shape):
        raise ValueError('Expected equal-sized grayscale frames')
    polygon = np.asarray(reference_polygon, float)
    if polygon.shape != (4, 2) or not np.isfinite(polygon).all() or not cv2.isContourConvex(polygon.astype(np.float32)):
        raise ValueError('Expected unoccluded fretboard polygon')
    mask = np.zeros_like(reference_gray); cv2.fillConvexPoly(mask, polygon.round().astype(np.int32), 255)
    before = cv2.goodFeaturesToTrack(reference_gray, 200, .01, 3, mask=mask)
    if before is None or len(before) < 12:
        return None, {'reason': 'too_few_board_features'}
    after, status, _ = cv2.calcOpticalFlowPyrLK(reference_gray, current_gray, before, None)
    if after is None or status is None:
        return None, {'reason': 'forward_tracking_failed'}
    back, back_status, _ = cv2.calcOpticalFlowPyrLK(current_gray, reference_gray, after, None)
    if back is None or back_status is None:
        return None, {'reason': 'backward_tracking_failed'}
    error = np.linalg.norm((back - before).reshape(-1, 2), axis=1)
    keep = (status.ravel() == 1) & (back_status.ravel() == 1) & np.isfinite(error) & (error < .75)
    a, b = before.reshape(-1, 2)[keep], after.reshape(-1, 2)[keep]
    if len(a) < 12:
        return None, {'reason': 'too_few_consistent_tracks'}
    matrix, inliers = cv2.findHomography(a, b, cv2.RANSAC, 1.)
    if matrix is None or inliers.sum() < 12 or inliers.mean() < .7:
        return None, {'reason': 'inconsistent_board_motion'}
    try:
        updated = calibration.project(calibration.intersections.reshape(-1, 2), matrix).reshape(6, 2, 2)
        board = BoardCalibration(updated, calibration.far_fret)
    except (ValueError, np.linalg.LinAlgError):
        return None, {'reason': 'invalid_projective_board'}
    if np.any(updated < 0) or np.any(updated >= reference_gray.shape[::-1]):
        return None, {'reason': 'board_left_image'}
    reprojection = np.linalg.norm(calibration.project(a, matrix) - b, axis=1)
    return board, {
        'inliers': int(inliers.sum()), 'tracks': len(a), 'inlier_fraction': float(inliers.mean()),
        'median_inlier_fit_error_px': float(np.median(reprojection[inliers.ravel() == 1])),
        'warning': 'Track-consistency residual, not independent calibration ground-truth error.'}
