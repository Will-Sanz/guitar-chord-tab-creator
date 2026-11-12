import unittest
import numpy as np
from nine_pair_specialists import couple, probabilities, safeguard


class PairSpecialistTests(unittest.TestCase):
    def test_coupling_recovers_consistent_multiclass_probabilities(self):
        p = np.arange(1, 10, dtype=float); p /= p.sum()
        pair = p[None, :, None] / (p[None, :, None] + p[None, None, :])
        np.testing.assert_allclose(probabilities(couple(pair), 1)[0], p, atol=1e-12)

    def test_disabled_guard_is_exact_original_and_missing_is_unknown(self):
        base = np.zeros((2, 10)); base[:, 1] = 1; p = np.zeros((2, 9)); p[:, 8] = 1; pair = np.full((2, 9, 9), .99)
        np.testing.assert_array_equal(safeguard(p, pair, base, np.ones(2, bool), 1.01), base)
        out = safeguard(p, pair, base, np.array([True, False]), .95)
        np.testing.assert_array_equal(out.argmax(1), [8, 9]); np.testing.assert_allclose(out.sum(1), 1)


if __name__ == '__main__': unittest.main()
