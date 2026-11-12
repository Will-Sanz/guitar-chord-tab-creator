import unittest
import numpy as np
from manual_neck_pilot import string_coordinates


class ManualReferenceTest(unittest.TestCase):
    def test_projection_and_degenerate_reference(self):
        points = np.tile([10., 15.], (21, 1))
        np.testing.assert_allclose(string_coordinates(points, [[0,5],[0,25],[20,25],[20,5]]), 2.5)
        with self.assertRaises(ValueError):
            string_coordinates(points, [[0,0]]*4)
