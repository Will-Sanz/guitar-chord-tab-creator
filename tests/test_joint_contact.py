import importlib.util
import io
import unittest
import tempfile
import json
from pathlib import Path

import numpy as np

from joint_contact_data import read_annotation, project, crop_hand


class AnnotationTests(unittest.TestCase):
    def test_release_extractor_rejects_traversal_before_writing(self):
        import zipfile
        from scripts.prepare_joint_contact_release import prepare
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);archive=root/'source.zip'
            with zipfile.ZipFile(archive,'w')as z:z.writestr('../outside.npy',b'bad')
            with self.assertRaises(ValueError):prepare(archive,root/'raw')
            self.assertFalse((root/'raw').exists());self.assertFalse((root/'outside.npy').exists())


    def test_loader_preserves_masks_and_excludes_reserved_rows(self):
        from joint_contact_model import load_data
        from supervised_model import sha256
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            np.savez_compressed(root/'inputs.npz',images=np.zeros((2,128,128,3),np.uint8),points=np.zeros((2,21,2),np.float32),valid=np.zeros((2,21),bool),contacts=np.zeros((2,5),np.float32),contact_valid=np.zeros((2,5),bool))
            (root/'manifest.json').write_text(json.dumps([{'split':'train'},{'split':'reserve'}]))
            (root/'provenance.json').write_text(json.dumps({'inputs_sha256':sha256(root/'inputs.npz'),'manifest_sha256':sha256(root/'manifest.json')}))
            images,points,valid,contacts,known,rows,_=load_data([root])
            self.assertEqual(images.shape,(1,128,128,3));self.assertFalse(valid.any());self.assertFalse(known.any());self.assertEqual(len(rows),1)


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


@unittest.skipUnless(importlib.util.find_spec('mediapipe'),'Optional crop runtime')
class RescueTests(unittest.TestCase):
    def test_C_rescue_preserves_existing_C_scores_and_rejects_G_D_losses(self):
        from pathlib import Path
        import importlib.util
        spec=importlib.util.spec_from_file_location('joint_contact_runner',Path('results/joint_contact_2026_11_09/run.py'))
        runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
        rgb=np.array([[.1,.8,.1],[.1,.8,.1],[.1,.1,.8],[.51,.49,0]])
        geometry=np.array([[.9,.05,.05],[.7,.2,.1],[.1,.1,.8],[.99,.01,0]])
        protected,use=runner.rescue(rgb,geometry,[True]*4,.8)
        self.assertEqual(protected.argmax(1).tolist(),[0,1,2,0])
        np.testing.assert_array_equal(protected[-1],rgb[-1])
        self.assertTrue(runner.guard([0,1,2,0],rgb.argmax(1),protected.argmax(1)))
        unsafe,_=runner.rescue(rgb,geometry,[True]*4,.6)
        self.assertFalse(runner.guard([0,1,2,0],rgb.argmax(1),unsafe.argmax(1)))
        missing,_=runner.rescue(rgb,geometry,[False]*4,.4)
        np.testing.assert_array_equal(missing,rgb)


@unittest.skipUnless(importlib.util.find_spec('torch'),'Optional training environment')
class JointContactTests(unittest.TestCase):
    def test_uncalibrated_peak_mass_does_not_impersonate_visibility(self):
        from unittest.mock import patch
        from joint_contact_model import Predictor
        field=np.zeros((128,128,3),np.uint8)
        xy=np.c_[np.linspace(30,90,21),np.linspace(40,100,21)].astype(np.float32)
        model=Predictor.__new__(Predictor)
        model.predict=lambda canvas:(np.c_[xy,np.full(21,.001)],np.zeros(5))
        with patch('chord_geometry.mediapipe_points',return_value=xy):
            features,available=model.features(field,None)
        self.assertTrue(available);self.assertEqual(features.shape,(81,))
        with patch('chord_geometry.mediapipe_points',return_value=None):
            features,available=model.features(field,None)
        self.assertFalse(available);self.assertFalse(features.any())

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
