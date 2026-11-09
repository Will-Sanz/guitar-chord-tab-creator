import unittest
import numpy as np
from joint_fingers_experiment import columns


class WorkingFingerTests(unittest.TestCase):
    def test_subsets_keep_matching_world_features_and_availability(self):
        for family,size,block in [('three',169,84),('four',289,144)]:
            c=columns(family);self.assertEqual(len(c),size);self.assertEqual(len(set(c)),size);self.assertEqual(c[-1],440);np.testing.assert_array_equal(c[block:2*block],c[:block]+220)
        self.assertTrue(set(columns('three'))<=set(columns('four')))

    def test_thumb_and_little_finger_exclusion_is_explicit(self):
        ii,jj=np.triu_indices(21,1)
        for family,end in [('three',17),('four',21)]:
            c=columns(family);pairs=c[c<210];self.assertTrue(set(ii[pairs])|set(jj[pairs])<=set([0,*range(5,end)]));self.assertNotIn(210,c);self.assertNotIn(211,c)
        with self.assertRaises(ValueError):columns('invalid')


if __name__=='__main__':unittest.main()
