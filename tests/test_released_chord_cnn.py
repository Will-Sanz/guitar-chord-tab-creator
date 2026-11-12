import unittest
import numpy as np
from benchmark_released_chord_cnn import label_mapping, remap
from nine_chord_followup import LABELS


class ReleasedModelTests(unittest.TestCase):
    def test_unknown_label_order_is_learned_without_using_test_labels(self):
        permutation = np.array([8, 2, 6, 0, 10, 3, 1, 7, 5]); q = np.eye(11)[permutation]
        rows = [{'chord': c, 'corpus': 'test', 'instructor_id': 'p', 'group': c} for c in LABELS[:-1]]
        mapping = label_mapping(q, rows); np.testing.assert_array_equal(mapping, permutation)
        np.testing.assert_array_equal(remap(q, mapping), np.eye(10)[:9])
        extra = remap(np.eye(11)[[4, 9]], mapping)
        np.testing.assert_array_equal(extra.argmax(1), [9, 9]); np.testing.assert_allclose(extra.sum(1), 1)


if __name__ == '__main__': unittest.main()
