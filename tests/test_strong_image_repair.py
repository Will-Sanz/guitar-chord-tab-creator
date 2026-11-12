import unittest
import numpy as np
from strong_image_repair import correct


class CorrectionTests(unittest.TestCase):
    def test_preserves_unrelated_classes_and_corrections_do_not_cascade(self):
        base=np.eye(10)[[0,1,2,8,3,5,6]]
        p=correct(base,{'F':np.full(7,.9),'Dm':np.full(7,.95)},{'F':.7,'Dm':.7})
        np.testing.assert_array_equal(p.argmax(1),[0,8,7,7,3,5,6])
        np.testing.assert_array_equal(p[[0,4,5,6]],base[[0,4,5,6]])
        np.testing.assert_allclose(p.sum(1),1)

    def test_disabled_route_is_exact_baseline(self):
        base=np.eye(10)[[1,2,8]]
        p=correct(base,{'F':np.ones(3),'Dm':np.ones(3)},{'F':1.01,'Dm':1.01})
        np.testing.assert_array_equal(p,base)
        with self.assertRaises(ValueError):correct(base,{'F':np.full(3,np.nan),'Dm':np.ones(3)},{'F':.7,'Dm':.7})
