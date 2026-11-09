import unittest
import numpy as np
from eight_chord_centered import center_rgb


class Detector:
    def __init__(self, box):
        self.box = box

    def detect(self, rgb):
        return self.box


class CenteredInputTests(unittest.TestCase):
    def test_shared_crop_clamps_boundaries_preserves_color_and_missing_hand(self):
        rgb = np.full((224, 224, 3), (201, 22, 93), dtype=np.uint8)
        image, available, box = center_rgb(rgb, Detector([0, 0, 40, 60]))
        self.assertTrue(available); self.assertEqual(image.shape, rgb.shape)
        self.assertEqual(box[:2], [0, 0]); self.assertEqual(image[112, 112].tolist(), [201, 22, 93])
        original, available, box = center_rgb(rgb, Detector(None))
        self.assertIs(original, rgb); self.assertFalse(available); self.assertIsNone(box)
        with self.assertRaises(ValueError):
            center_rgb(rgb, Detector([0, 0, float('nan'), 30]))
        with self.assertRaises(ValueError):
            center_rgb(rgb[:10], Detector(None))


if __name__ == '__main__':
    unittest.main()
