import importlib.util
import io
import unittest

import numpy as np

from joint_contact_data import read_annotation, project, crop_hand


class AnnotationTests(unittest.TestCase):
    def test_restricted_numpy_dictionary_reader_and_unknown_globals(self):
        points=np.zeros((21,4));points[:,-1]=1
        stream=io.BytesIO();np.save(stream,{'left':points})
        np.testing.assert_array_equal(read_annotation(stream.getvalue(),4)['left'],points)
        class Unsupported:
            def __reduce__(self):return eval,('1+1',)
        stream=io.BytesIO();np.save(stream,Unsupported())
        with self.assertRaisesRegex(ValueError,'Unsupported dataset pickle global'):
            read_annotation(stream.getvalue())
        stream=io.BytesIO();np.save(stream,np.zeros((21,3)))
        with self.assertRaises(ValueError):read_annotation(stream.getvalue())

    def test_fisheye_projection_matches_independent_formula_and_crop_roundtrip(self):
        import cv2
        p=np.c_[np.linspace(-.2,.2,21),np.linspace(.1,.3,21),np.ones(21),np.ones(21)]
        intr=np.array([500,510,320,240,0,0,0,0.])
        xy=project(p,np.eye(4),intr)
        radius=np.linalg.norm(p[:,:2],axis=1);factor=np.arctan(radius)/radius
        expected=p[:,:2]*factor[:,None]*[500,510]+[320,240]
        np.testing.assert_allclose(xy[:,:2],expected,atol=1e-9)
        image=np.zeros((480,640,3),np.uint8);crop,positions,valid,matrix=crop_hand(image,xy[:,:2],xy[:,2])
        self.assertEqual(crop.shape,(128,128,3));self.assertTrue(valid.all())
        recovered=np.c_[positions,np.ones(21)]@cv2.invertAffineTransform(matrix).T
        np.testing.assert_allclose(recovered,expected,atol=1e-5)
        self.assertIsNone(crop_hand(image,xy[:,:2],np.zeros(21)))


@unittest.skipUnless(importlib.util.find_spec('torch'),'Optional training environment')
class JointContactTests(unittest.TestCase):
    def test_joint_and_contact_unknown_masks_have_zero_loss_gradient(self):
        import torch
        from joint_contact_model import loss,network
        torch.set_num_threads(2)
        model=network();model.eval();a,b=model(torch.zeros(1,3,128,128))
        self.assertEqual(tuple(a.shape),(1,21,128,128));self.assertEqual(tuple(b.shape),(1,5))
        points=torch.zeros(1,21,2);valid=torch.zeros(1,21,dtype=torch.bool)
        contacts=torch.zeros(1,5);known=torch.tensor([[False,True,False,False,False]])
        first=loss(a,b,points,valid,contacts,known)
        contacts=contacts.clone();points=points.clone();contacts[:,[0,2,3,4]]=99;points[:]=999
        torch.testing.assert_close(first,loss(a,b,points,valid,contacts,known))
        ga,gb=torch.autograd.grad(first,(a,b))
        self.assertEqual(float(ga.abs().sum()),0)
        self.assertEqual(float(gb[:,[0,2,3,4]].abs().sum()),0)
        self.assertGreater(float(gb[:,1].abs().sum()),0)


if __name__=='__main__':unittest.main()
