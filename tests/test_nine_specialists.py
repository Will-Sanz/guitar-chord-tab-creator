import unittest
import numpy as np
from nine_joint_specialists import route, hold_guard


class SpecialistTests(unittest.TestCase):
    def test_string_reference_retains_information_lost_by_joint_distances(self):
        import cv2
        from guifir_pose import board_relationships
        from joint_graph_experiment import graph_features
        rgb = np.full((224, 224, 3), 200, np.uint8)
        for y in range(80, 141, 12): cv2.line(rgb, (5, y), (218, y), (0, 0, 0), 1)
        for x in range(30, 211, 30): cv2.line(rgb, (x, 70), (x, 150), (0, 0, 0), 1)
        rng = np.random.default_rng(581); points = np.c_[rng.uniform(50, 150, (21, 2)), np.ones(21)]
        shifted = points.copy(); shifted[:, 1] += 12
        np.testing.assert_allclose(graph_features(points), graph_features(shifted), atol=1e-6)
        a, ok_a, _ = board_relationships(rgb, points); b, ok_b, _ = board_relationships(rgb, shifted)
        self.assertTrue(ok_a and ok_b)
        self.assertGreater(np.linalg.norm(a[62:104] - b[62:104]), 1.)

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
