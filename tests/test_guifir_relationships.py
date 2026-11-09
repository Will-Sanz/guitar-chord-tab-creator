import importlib.util
import unittest
import cv2
import numpy as np
from guifir_pose import hand_transform,decode_joints,board_relationships,FEATURE_SIZE
from guifir_relationships import family,role,targets


class GuiFiRDataTests(unittest.TestCase):
    def test_source_groups_and_unplayed_strings(self):
        self.assertEqual(family('acoustic_Song_8'),family('Song_1'))
        self.assertEqual(role('acoustic_Song_8'),role('Song_1'))
        y,known=targets({'frame_tab':[20,3,2,0,1,20],'frame_capo':0})
        self.assertEqual(known.tolist(),[False,True,True,True,True,False]);self.assertEqual(y[3],0)
        for bad in ([0]*5,[21]*6,[-1]*6,[.5]*6):
            with self.assertRaises(ValueError):targets({'frame_tab':bad,'frame_capo':0})
        with self.assertRaises(ValueError):targets({'frame_tab':[0]*6,'frame_capo':2})

    def test_simcc_axes_and_inverse_crop(self):
        matrix=hand_transform([40,30,140,110]);x=np.zeros((1,21,512),np.float32);y=x.copy()
        expected=np.c_[np.arange(21)+40,np.arange(21)+60].astype(np.float32)
        for i,(a,b)in enumerate(expected.astype(int)):x[0,i,a*2]=.8;y[0,i,b*2]=.7
        result=decode_joints(x,y,matrix)
        recovered=np.c_[result[:,:2],np.ones(21)]@matrix.T
        np.testing.assert_allclose(recovered,expected,atol=1e-5);np.testing.assert_allclose(result[:,2],.7)
        with self.assertRaises(ValueError):decode_joints(x[:,:,:384],y,matrix)
        with self.assertRaises(ValueError):hand_transform([0,0,0,1])

    def test_board_features_have_explicit_missing_and_grid_state(self):
        image=np.zeros((256,256,3),np.uint8)
        points=np.c_[np.linspace(80,160,21),np.linspace(80,160,21),np.ones(21)].astype(np.float32)
        values,available,_=board_relationships(image,points);self.assertFalse(available);self.assertFalse(values.any())
        for y in range(90,141,10):cv2.line(image,(10,y),(245,y),(255,255,255),1)
        for x in range(20,241,20):cv2.line(image,(x,85),(x,145),(255,255,255),1)
        values,available,details=board_relationships(image,points)
        self.assertTrue(available);self.assertEqual(values.shape,(FEATURE_SIZE,));self.assertTrue(np.isfinite(values).all())
        self.assertFalse(details['contact_verified']);self.assertFalse(details['absolute_frets_verified'])


@unittest.skipUnless(importlib.util.find_spec('torch'),'Optional training environment')
class GuiFiRLossTests(unittest.TestCase):
    def test_sparse_target_mask_gradients_and_global_batch_aggregation(self):
        import torch
        from guifir_relationships import weighted_loss,network
        torch.set_num_threads(2);logits=torch.randn(3,6,20,requires_grad=True);truth=torch.zeros(3,6,dtype=torch.long)
        known=torch.tensor([[True,False,True,False,False,False]]*3);weights=torch.tensor([[1.]*6,[2.]*6,[.5]*6])
        numerator,denominator=weighted_loss(logits,truth,known,weights);parts=[weighted_loss(logits[a:b],truth[a:b],known[a:b],weights[a:b])for a,b in ((0,1),(1,3))]
        torch.testing.assert_close(numerator/denominator,sum(a for a,_ in parts)/sum(b for _,b in parts))
        changed=truth.clone();changed[~known]=19;other,_=weighted_loss(logits,changed,known,weights);torch.testing.assert_close(numerator,other)
        grad,=torch.autograd.grad(numerator,logits);self.assertEqual(float(grad[~known].abs().sum()),0.)
        self.assertEqual(tuple(network()(torch.zeros(2,FEATURE_SIZE)).shape),(2,120))


if __name__=='__main__':unittest.main()
