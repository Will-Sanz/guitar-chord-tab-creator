import unittest
import numpy as np
import torch
from finger_string_fret_experiment import RefinedDetector, descriptor


class JointRefinementTests(unittest.TestCase):
    def test_zero_refinement_preserves_first_pass_and_receives_gradients(self):
        torch.set_num_threads(2)
        model=RefinedDetector().eval()
        first,second=model.stages(torch.zeros(1,3,128,128))
        torch.testing.assert_close(first[0],second[0],rtol=0,atol=0)
        torch.testing.assert_close(first[1],second[1],rtol=0,atol=0)
        second[0].mean().backward()
        self.assertGreater(float(model.delta.weight.grad.abs().sum()),0)

    def test_missing_references_have_finite_fixed_descriptor(self):
        prediction={'fingers':np.zeros((4,3)),'strings':np.zeros((6,3)),
                    'frets':np.empty((0,3)),'finger_valid':np.zeros(4,bool),'string_valid':np.zeros(6,bool)}
        x=descriptor(prediction)
        self.assertEqual(x.shape,(62,)); self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x[30],0)
