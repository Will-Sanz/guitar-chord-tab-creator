import unittest
import numpy as np
from joint_world_experiment import combine


class WorldFusionTests(unittest.TestCase):
    def test_missing_world_keeps_2D_and_sets_explicit_flag(self):
        p=np.random.default_rng(3).normal(size=(21,3));x,ok=combine(p,np.zeros((21,3)),.9)
        self.assertTrue(ok);self.assertEqual(x.shape,(441,));self.assertEqual(x[-1],0);self.assertGreater(np.linalg.norm(x[:220]),0);self.assertEqual(np.linalg.norm(x[220:440]),0)
        absent,ok=combine(None,None,0);self.assertFalse(ok);self.assertEqual(np.linalg.norm(absent),0)

    def test_world_presence_gate_is_fixed_and_retains_z(self):
        p=np.random.default_rng(4).normal(size=(21,3));x,_=combine(p,p,.5);low,_=combine(p,p,.499)
        self.assertEqual(x[-1],1);self.assertGreater(np.linalg.norm(x[220:440]),0);self.assertEqual(low[-1],0);np.testing.assert_array_equal(x[:220],low[:220])


if __name__=='__main__':unittest.main()
