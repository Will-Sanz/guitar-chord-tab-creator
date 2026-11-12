import unittest
import numpy as np
from chord_context_repair import view_kernel, standardized, probabilities


class ViewKernelTests(unittest.TestCase):
    def test_bad_geometry_cannot_erase_rgb_similarity(self):
        rgb=np.zeros((1,1)); bad=np.full((1,1),1000.)
        np.testing.assert_allclose(view_kernel(rgb,bad,.5),.5)
        np.testing.assert_allclose(view_kernel(rgb,bad,0),1)
        self.assertLess(float(np.exp(-.5*(rgb+bad))[0,0]),1e-200)
        with self.assertRaises(ValueError):view_kernel(rgb,bad,2)

    def test_normalization_fits_training_only_and_unknown_mass(self):
        train=np.array([[0.,0.],[2.,2.]]); query=np.array([[100.,100.]])
        _,q,mean,std=standardized(train,query,np.ones(2))
        np.testing.assert_array_equal(mean,[1,1]);np.testing.assert_array_equal(std,[1,1]);np.testing.assert_array_equal(q,[[12,12]])
        p=probabilities(np.zeros((1,2)),{'coef':np.ones((2,9))})
        np.testing.assert_allclose(p.sum(1),1);self.assertEqual(p[0,-1],0)
