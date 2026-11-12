import io
import unittest
import zipfile
import numpy as np
from freihand_subset import RangeFile, project


class SubsetTests(unittest.TestCase):
    def test_projection(self):
        xyz=np.tile([1.,2.,2.],(21,1)); k=np.diag([100.,100.,1.])
        np.testing.assert_allclose(project(xyz,k),np.tile([50.,100.],(21,1)))
        with self.assertRaises(ValueError): project(xyz*0,k)

    def test_generic_annotations_do_not_supervise_guitar_references(self):
        import torch
        from finger_fret_named import target_maps
        points=torch.zeros(1,11,20,2); valid=torch.zeros(1,11,20,dtype=torch.bool)
        points[:,:4,0]=64; valid[:,:4,0]=True
        _,mask=target_maps(points,valid)
        self.assertTrue(bool(mask[:,:4].all()))
        self.assertEqual(float(mask[:,4:].sum()),0)

    def test_seekable_zip_ranges_and_budget(self):
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,'w') as z:z.writestr('sample.txt','abc')
        data=buffer.getvalue()
        class Session:
            def get(self,url,headers,timeout,stream):
                a,b=map(int,headers['Range'].split('=')[1].split('-'))
                return type('Response',(),{'status_code':206,'headers':{'Content-Range':f'bytes {a}-{b}/{len(data)}'},'raw':io.BytesIO(data[a:b+1]),'close':lambda self:None})()
        remote=RangeFile('test',len(data),Session(),block_size=16)
        with zipfile.ZipFile(remote) as z:self.assertEqual(z.read('sample.txt'),b'abc')
        self.assertLessEqual(remote.downloaded,len(data))
        with self.assertRaises(ValueError):RangeFile('test',len(data),Session(),block_size=16,max_bytes=1).read(2)
