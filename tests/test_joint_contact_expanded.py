import io
import importlib.util
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

import cv2
import numpy as np
from joint_contact_expanded import prepare_recording
from supervised_model import sha256


class ExpandedPreparationTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('torch'),'Optional training environment')
    def test_weighted_contacts_are_batch_partition_invariant_and_mask_unknowns(self):
        import torch
        from joint_contact_expanded import contact_terms
        logits=torch.tensor([[0.]*5,[0.]*5,[2.]*5],requires_grad=True);truth=torch.tensor([[1.]*5,[0.]*5,[1.]*5])
        known=torch.tensor([[.75]*5,[.75]*5,[1.5]*4+[0.]])
        total,count=contact_terms(logits,truth,known,torch.ones(5))
        parts=[contact_terms(logits[a:b],truth[a:b],known[a:b],torch.ones(5))for a,b in ((0,2),(2,3))]
        torch.testing.assert_close(total/count,sum(x for x,_ in parts)/sum(n for _,n in parts))
        expected=(7.5*torch.log(torch.tensor(2.))+6*torch.nn.functional.softplus(torch.tensor(-2.)))/13.5
        torch.testing.assert_close(total/count,expected)
        naive=(2*parts[0][0]/parts[0][1]+parts[1][0]/parts[1][1])/3
        self.assertGreater(float((total/count-naive).abs().detach()),.01)
        gradient,=torch.autograd.grad(total,logits);self.assertEqual(float(gradient[2,4]),0.)

    def test_whole_capture_role_and_missing_contacts_survive_projection(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);archive=root/'source.tar'
            xyz=np.c_[np.linspace(-.4,.4,21),np.linspace(-.2,.2,21),np.ones(21),np.ones(21)]
            p=io.BytesIO();np.save(p,{'left':xyz})
            c=io.BytesIO();np.savez(c,frame_ids=np.array([1]),world_to_camera=np.eye(4)[None],intrinsics=np.array([[100,100,64,64,0,0,0,0.]]))
            _,image=cv2.imencode('.jpg',np.zeros((128,128,3),np.uint8))
            data={'processed_data/hand_pose3d/00001.npy':p.getvalue(),'processed_data/finger_contact/annotations.json':json.dumps({'1':{'left_index':True}}).encode()}
            for cam in ('cam01','cam05','cam09'):
                data[f'processed_data/camera_params/{cam}/rgb.npz']=c.getvalue();data[f'exo/{cam}/images/00001.jpg']=image.tobytes()
            with tarfile.open(archive,'w')as t:
                for name,body in data.items():
                    info=tarfile.TarInfo('001_session_02/'+name);info.size=len(body);t.addfile(info,io.BytesIO(body))
            spec={'path':'session_02/001_session_02.tar','session':2,'split':'valid','sha256':sha256(archive)}
            meta=prepare_recording(archive,spec,root/'prepared')
            self.assertEqual(meta['crops'],3)
            rows=json.loads((root/'prepared/manifest.json').read_text());self.assertTrue(all(r['split']=='valid'and r['session']==2 for r in rows))
            with np.load(root/'prepared/inputs.npz',allow_pickle=False)as z:
                self.assertTrue(z['valid'].all());self.assertTrue(z['contacts'][:,1].all());self.assertTrue(z['contact_valid'][:,1].all())
                self.assertFalse(z['contact_valid'][:,[0,2,3,4]].any())
            with self.assertRaises(FileExistsError):prepare_recording(archive,spec,root/'prepared')


if __name__=='__main__':unittest.main()
