import unittest
import cv2
import numpy as np
from neck_reference import wire_bounds, update_features


class NeckReferenceTests(unittest.TestCase):
    def test_wire_spans_ignore_parallel_background_and_recover_borders(self):
        rgb = np.full((224, 224, 3), 200, np.uint8)
        for y in [20, 45, 80, 92, 104, 116, 128, 140]: cv2.line(rgb, (5, y), (215, y), (0, 0, 0), 1)
        for x in [25, 50, 75, 100]: cv2.line(rgb, (x, 80), (x, 140), (0, 0, 0), 2)
        points = np.c_[np.linspace(150, 180, 21), np.linspace(90, 140, 21), np.ones(21)]; points[0, :2] = [170, 180]
        bounds = wire_bounds(rgb, points, {'axis': [1., 0.], 'origin': [0, 20], 'width': 120})
        self.assertIsNotNone(bounds)
        self.assertAlmostEqual(np.polyval(bounds['top'], 160), 80, delta=4)
        self.assertAlmostEqual(np.polyval(bounds['bottom'], 160), 140, delta=4)
        self.assertIsNone(wire_bounds(np.full_like(rgb, 200), points, {'axis': [1., 0.], 'origin': [0, 20], 'width': 120}))

    def test_one_string_translation_changes_coordinates_by_one(self):
        features = np.zeros(281, np.float32); features[104:125] = 1
        points = np.c_[np.linspace(20, 100, 21), np.full(21, 80.), np.ones(21)]
        bounds = {'axis': [1., 0.], 'top': [0., 50.], 'bottom': [0., 110.]}
        a = update_features(features, points, bounds); points[:, 1] += 12; b = update_features(features, points, bounds)
        np.testing.assert_allclose(b[62:104].reshape(21, 2)[:, 1] - a[62:104].reshape(21, 2)[:, 1], 1, atol=1e-6)


if __name__ == '__main__': unittest.main()
