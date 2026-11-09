import unittest
import numpy as np
from joint_world_direct_probe import network_input,decode


class DirectProbeTests(unittest.TestCase):
    def test_metadata_normalization_keeps_rgb_channel_order(self):
        image=np.full((448,448,3),[0,127,255],np.uint8);x=network_input(image)
        self.assertEqual(x.shape,(1,224,224,3));self.assertEqual(x.dtype,np.float32)
        np.testing.assert_allclose(x[0,0,0],[0,127/255,1])
        with self.assertRaises(ValueError):network_input(image.astype(float))

    def test_output_mapping_and_invalid_values(self):
        out=[np.arange(63,dtype=np.float32)[None],np.array([[.4]]),np.array([[.7]]),np.arange(63,dtype=np.float32)[None]*.01]
        xy,p,h,world=decode(out);self.assertEqual(p,.4);self.assertEqual(h,.7);self.assertEqual(xy[20,2],62);self.assertAlmostEqual(float(world[20,2]),.62,places=6)
        out[1]=np.array([[np.nan]])
        with self.assertRaises(ValueError):decode(out)


if __name__=='__main__':unittest.main()
