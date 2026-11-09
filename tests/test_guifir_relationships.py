import importlib.util
import unittest
import cv2
import numpy as np
from guifir_pose import hand_transform,decode_joints,board_relationships,FEATURE_SIZE
from guifir_relationships import family,role,targets


class GuiFiRDataTests(unittest.TestCase):
    def test_hand_conditioned_grid_joins_crossing_fragments_and_ignores_distant_lines(self):
        from guifir_grid import hand_fret_profile
        image=np.zeros((256,256,3),np.uint8)
        for y in range(90,141,10):cv2.line(image,(10,y),(245,y),(255,255,255),1)
        for x in range(20,241,20):cv2.line(image,(x,85),(x,145),(255,255,255),1)
        for y in (5,15,25):cv2.line(image,(0,y),(255,y),(255,255,255),2)
        points=np.c_[np.linspace(100,140,21),np.linspace(90,140,21),np.ones(21)].astype(np.float32)
        profile=hand_fret_profile(image,points);self.assertIsNotNone(profile);self.assertGreaterEqual(len(profile['wires']),3)
        self.assertGreater(profile['origin'][1],50);self.assertLess(profile['width'],80)

    def test_actual_intervals_handle_unequal_spacing_and_open_strings(self):
        from guifir_grid import interval_coordinates,refine
        wires=np.array([0.,10.,19.,27.1]);np.testing.assert_allclose(interval_coordinates([5,14.5,23.05],wires),[.5,1.5,2.5])
        self.assertLess(interval_coordinates([-5],wires)[0],0)
        with self.assertRaises(ValueError):interval_coordinates([1],[1,1])
        f=np.zeros(FEATURE_SIZE,np.float32);xy=np.c_[np.linspace(1,24,21),np.ones(21)*2];xy[8]=[5,2];f[62:104]=xy.ravel();f[104:125]=1;f[-6]=1
        refined,ok=refine(f,{'wires':wires.tolist(),'origin':[0,0],'gap':1})
        self.assertTrue(ok);self.assertAlmostEqual(float(refined[62:104].reshape(21,2)[8,0]),.5,places=5)
        occupancy=refined[155:275].reshape(6,20);self.assertTrue((occupancy[:,0]==0).all());self.assertGreater(occupancy[2,1],occupancy[2,5])

    def test_monitor_aggregates_missing_predictions_without_releasing_rows(self):
        from guifir_relationships import monitor_confusions,public_audit
        y=np.zeros((2,6),np.int64);pred=y.copy();pred[1,0]=-1;known=np.zeros((2,6),bool);known[:,0]=True
        cm=monitor_confusions(y,pred,known);self.assertEqual(int(cm.sum()),2);self.assertEqual(cm[0,0,0],1);self.assertEqual(cm[0,0,20],1)
        raw={'source_families':{'train':['a'],'valid':['b']}};published=public_audit(raw)
        self.assertNotEqual(published['source_families']['train'],['a']);self.assertEqual(raw['source_families']['train'],['a'])

    @unittest.skipUnless(importlib.util.find_spec('mediapipe'),'Optional existing evaluation helpers')
    def test_C_correction_preserves_existing_C_and_rejects_lost_G_D(self):
        import importlib.util
        from pathlib import Path
        spec=importlib.util.spec_from_file_location('guifir_runner',Path('results/guifir_geometry_2026_11_09/run.py'));runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
        rgb=np.array([[.1,.1,.8],[.1,.8,.1],[.1,.1,.8],[.51,.49,0]])
        p=np.array([[.95,.025,.025],[.2,.7,.1],[.1,.1,.8],[0,.5,.5]])
        result,use=runner.rescue(rgb,p,np.ones(4,bool),.9)
        self.assertEqual(result.argmax(1).tolist(),[0,1,2,0]);np.testing.assert_array_equal(result[3],rgb[3]);self.assertTrue(runner.guard([0,1,2,0],rgb.argmax(1),result.argmax(1)))
        p[1]=[.96,.02,.02];result,_=runner.rescue(rgb,p,np.ones(4,bool),.9);self.assertFalse(runner.guard([0,1,2,0],rgb.argmax(1),result.argmax(1)))
        result,_=runner.rescue(rgb,p,np.zeros(4,bool),.4);np.testing.assert_array_equal(result,rgb)

    @unittest.skipUnless(importlib.util.find_spec('mediapipe'),'Optional existing evaluation helpers')
    def test_complete_hold_and_partition_aggregation_retains_missing_geometry(self):
        import importlib.util
        from pathlib import Path
        spec=importlib.util.spec_from_file_location('guifir_runner',Path('results/guifir_geometry_2026_11_09/run.py'));runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
        rows=[];p=[];rgb=[]
        for split,repeats in [('external',2),('secondary',1),('hf_test',1)]:
            for label,name in enumerate(('C','G','D')):
                for view in range(repeats):
                    rows.append({'split':split,'chord':name,'hold_id':split+name,'frame_id':split+name+str(view)})
                    q=np.eye(3)[label];p.append(q);rgb.append(np.eye(3)[2]if label==0 else q)
        p=np.array(p);rgb=np.array(rgb);out,ledger,holds=runner.summarize(rows,p,np.ones(len(rows),bool),rgb,.9)
        self.assertTrue(out['guard_passed']);self.assertTrue(out['tutorial_C_improved']);self.assertEqual(len(holds),3);self.assertEqual(len(ledger),12)
        out,ledger,holds=runner.summarize(rows,p,np.zeros(len(rows),bool),rgb,.9)
        self.assertFalse(out['tutorial_C_improved']);self.assertTrue(all(r['pure']==3 and r['prediction']==r['baseline']for r in ledger))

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
    def test_grid_checkpoints_cannot_silently_use_uniform_reference_encoder(self):
        import torch,tempfile
        from pathlib import Path
        from guifir_grid import RefinedPredictor
        from guifir_relationships import RelationshipPredictor
        with tempfile.TemporaryDirectory()as directory:
            p=Path(directory)/'wrong.pt'
            for loader,wrong in [(RelationshipPredictor,RefinedPredictor.ARCHITECTURE),(RefinedPredictor,RelationshipPredictor.ARCHITECTURE)]:
                torch.save({'metadata':{'architecture':wrong},'state_dict':{}},p)
                with self.assertRaises(ValueError):loader(p)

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
