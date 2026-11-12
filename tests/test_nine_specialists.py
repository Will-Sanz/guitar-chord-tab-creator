import unittest
import numpy as np
from nine_joint_specialists import route, hold_guard


class SpecialistTests(unittest.TestCase):
    def test_routing_maps_all_nine_classes_and_missing_to_unknown(self):
        cgd = np.zeros((4, 10)); cgd[:, 1] = 1
        other = np.eye(6)[[0, 5, 2, 0]]; gate = np.array([[.9, .1], [.1, .9], [.1, .9], [.9, .1]])
        p = route(cgd, other, gate, np.array([True, True, True, False]), .5)
        np.testing.assert_array_equal(p.argmax(1), [1, 8, 5, 9]); np.testing.assert_allclose(p.sum(1), 1)
        with self.assertRaises(ValueError): route(cgd, other[:, :2], gate, np.ones(4, bool), .5)

    def test_guard_prevents_losing_cgd_and_counts_routing_failures(self):
        reference = [{'id': 'c', 'truth': 'C', 'prediction': 'C'}, {'id': 'e', 'truth': 'E', 'prediction': 'G'}]
        self.assertTrue(hold_guard(reference, [reference[0], {'id': 'e', 'truth': 'E', 'prediction': 'E'}]))
        self.assertFalse(hold_guard(reference, [{'id': 'c', 'truth': 'C', 'prediction': 'F'}, reference[1]]))


if __name__ == '__main__': unittest.main()
