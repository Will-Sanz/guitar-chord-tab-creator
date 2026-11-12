import unittest
import numpy as np
from ta_edge_experiment import fit, predict


class KernelWidthTests(unittest.TestCase):
    def test_saved_width_and_legacy_default_match_kernel_formula(self):
        x = np.array([[0., 0.], [1., 0.], [0., 2.], [2., 1.]])
        rows = [{'chord': c, 'corpus': 'test', 'instructor_id': 'test', 'group': str(i)} for i, c in enumerate(['C', 'G', 'C', 'G'])]
        query = np.array([[.4, .3], [1.7, .9]])
        for gamma in (.25, 1.):
            state = fit(x, rows, ('C', 'G'), 1., gamma)
            z = ((query - state['mean']) / state['std']).clip(-12, 12)
            distance = ((z[:, None] - state['centers'][None]) ** 2).mean(2)
            expected = np.maximum(np.exp(-gamma * distance) @ state['coef'], 0)
            expected /= expected.sum(1, keepdims=True)
            np.testing.assert_allclose(predict(query, state), expected, atol=1e-12)
            if gamma == 1.:
                state.pop('gamma')
                np.testing.assert_allclose(predict(query, state), expected, atol=1e-12)
        for gamma in (0., -1., np.nan):
            with self.assertRaises(ValueError): fit(x, rows, ('C', 'G'), 1., gamma)


if __name__ == '__main__': unittest.main()
