import unittest
import numpy as np
from joint_graph_experiment import graph_features,weights
from joint_augmented_experiment import augmented_views


class AugmentedGraphTests(unittest.TestCase):
    def test_view_changes_only_projected_geometry(self):
        p=np.random.default_rng(12).normal(size=(21,2));feature=np.r_[graph_features(p),np.linspace(0,1,220),1].astype(np.float32);views,reason=augmented_views(feature)
        self.assertEqual(reason,'usable');self.assertEqual(len(views),2)
        for v in views:
            self.assertEqual(v.shape,(441,));np.testing.assert_array_equal(v[220:],feature[220:]);self.assertGreater(np.linalg.norm(v[:220]-feature[:220]),.01)
        views,reason=augmented_views(np.zeros(441));self.assertEqual(views,[]);self.assertEqual(reason,'rank_deficient')

    def test_capture_weight_is_split_across_views(self):
        rows=[{'chord':c,'corpus':'photo','instructor_id':'person','group':g}for c in ('C','G','D')for g in ('one','two')];aug=rows+[dict(rows[0]),dict(rows[0])];a=weights(rows);b=weights(aug)
        np.testing.assert_allclose(b[[0,6,7]].sum()/b.sum(),a[0]/a.sum())


if __name__=='__main__':unittest.main()
