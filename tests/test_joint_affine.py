import tempfile
import unittest
from pathlib import Path
import numpy as np
import joint_graph_experiment as original
from joint_affine_experiment import canonical_graph,palm_features,load_state,DESCRIPTOR


class AffineGraphTests(unittest.TestCase):
    def points(self):
        p=np.random.default_rng(581).normal(size=(21,2));p[0]=[0,0];p[9]=[.1,1];p[5]=[-.6,.7];p[17]=[.6,.8];return p

    def test_affine_canonicalization_is_invariant_and_matches_direct_points(self):
        p=self.points();reference,ok,_=palm_features(p);self.assertTrue(ok)
        for matrix in [np.eye(2),np.array([[2,.8],[.2,.4]]),np.array([[-.7,.3],[.1,2.]])]:
            q=p@matrix.T+[42,-15];via_distances,ok,reason=canonical_graph(original.graph_features(q));self.assertTrue(ok,reason);np.testing.assert_allclose(via_distances,reference,atol=2e-4)
            direct,ok,_=palm_features(q);self.assertTrue(ok);np.testing.assert_allclose(direct,reference,atol=1e-5)

    def test_degenerate_and_inconsistent_joints_are_unavailable(self):
        value,ok,_=palm_features(np.c_[np.arange(21),np.arange(21)]);self.assertFalse(ok);self.assertFalse(value.any())
        value,ok,_=canonical_graph(np.zeros(220));self.assertFalse(ok)
        f=original.graph_features(self.points());f[0]=15;_,ok,reason=canonical_graph(f);self.assertFalse(ok);self.assertEqual(reason,'inconsistent_clipped_distances')
        with self.assertRaises(ValueError):canonical_graph(np.full(220,np.nan))

    def test_descriptor_guard_prevents_cross_loading(self):
        state={'mean':np.zeros(220),'std':np.ones(220),'kind':np.array('linear3'),'classes':np.array(3),'gamma':np.array(0.),'regularization':np.array(1.),'coef':np.zeros((221,3))}
        with tempfile.TemporaryDirectory()as d:
            path=Path(d)/'model.npz';np.savez(path,**state)
            with self.assertRaises(ValueError):load_state(path)
            np.savez(path,**state,descriptor=np.array(DESCRIPTOR));loaded=load_state(path);np.testing.assert_array_equal(loaded['coef'],state['coef'])
            with self.assertRaises((ValueError,TypeError)):original.load_state(path)


if __name__=='__main__':unittest.main()
