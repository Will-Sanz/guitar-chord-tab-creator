import unittest
import numpy as np
from joint_world_probe import align_hand,world_features,select


class WorldProbeTests(unittest.TestCase):
    def test_world_descriptor_preserves_z_and_similarity_invariance(self):
        p=np.random.default_rng(581).normal(size=(21,3));p[0]=0;p[9]=[0,1,.2];rotation=np.linalg.qr(np.random.default_rng(5).normal(size=(3,3)))[0]
        np.testing.assert_allclose(world_features(p),world_features(p@rotation*3+[10,20,-15]),atol=1e-6)
        flat=p.copy();flat[:,2]=0;self.assertGreater(np.linalg.norm(world_features(p)-world_features(flat)),.1)
        with self.assertRaises(ValueError):world_features(np.zeros((21,3)))

    def test_crop_orients_middle_MCP_up_and_retains_all_joints(self):
        p=np.random.default_rng(7).uniform(30,150,(21,2));p[0]=[80,100];p[9]=[120,110];image=np.zeros((180,180,3),np.uint8);crop,matrix=align_hand(image,p);q=np.c_[p,np.ones(21)]@matrix.T
        self.assertEqual(crop.shape,(448,448,3));self.assertLess(q[9,1],q[0,1]);self.assertAlmostEqual(q[9,0],q[0,0]);self.assertTrue(((q>0)&(q<448)).all())

    def test_probe_samples_distinct_training_holds_across_all_people(self):
        rows=[{'view':v,'corpus':'tutorial','chord':c,'instructor_id':person,'hold_id':f'{c}:{person}:{hold}'}for c in ('C','G','D')for person in ('a','b','c','d')for hold in range(3)for v in (0,1)]
        ids=select(rows);self.assertEqual(len(ids),30);self.assertEqual(len({rows[i]['hold_id']for i in ids}),30)
        for c in ('C','G','D'):self.assertEqual(len({rows[i]['instructor_id']for i in ids if rows[i]['chord']==c}),4)


if __name__=='__main__':unittest.main()
