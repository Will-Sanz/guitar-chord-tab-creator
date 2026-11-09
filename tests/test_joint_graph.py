import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from joint_graph_experiment import graph_features,weights,distance,fit_state,predict,hold_metrics,rescue,load_state,labeled_photos,photo,SIZE


class GraphTests(unittest.TestCase):
    def test_missing_chord_labels_are_not_negative_examples_and_packs_resolve(self):
        from PIL import Image
        rows=[{'split':split,'chord':chord}for split,chord in [('train',None),('train','C'),('train','Am'),('valid','G'),('test','F')]]
        self.assertEqual([r['chord']for r in labeled_photos(rows)],['C','Am'])
        seen=[]
        def digest(p):seen.append(p);return 'expected'
        with patch('joint_graph_experiment.sha256',side_effect=digest),patch('PIL.Image.open',return_value=Image.fromarray(np.zeros((32,32,3),np.uint8))):
            for pack in ('original','supplemental'):self.assertEqual(photo({'image':'1/image.jpg','raw_pack':pack,'image_sha256':'expected','crop':[2,3,25,29]}).shape,(224,224,3))
        self.assertEqual([p.parts[-3]for p in seen],['albert_data','albert_extra'])

    def test_similarity_and_reflection_invariance_preserve_bend_changes(self):
        rng=np.random.default_rng(581);p=rng.normal(size=(21,2));p[9]=p[0]+[.2,1]
        angle=.71;rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        for matrix in [rotation,rotation@np.diag([-1,1])]:np.testing.assert_allclose(graph_features(p),graph_features(p@matrix*7+[115,-93]),atol=2e-6)
        changed=p.copy();changed[8]+=[1,2];self.assertGreater(np.linalg.norm(graph_features(changed)-graph_features(p)),.1)
        with self.assertRaises(ValueError):graph_features(np.zeros((21,2)))
        with self.assertRaises(ValueError):graph_features(np.full((21,2),np.nan))

    def test_weights_do_not_let_repeated_frames_dominate_a_class(self):
        rows=[{'chord':c,'corpus':'public','instructor_id':'unknown','group':g}for c in ('C','G','D')for g,n in [('one',1),('many',10)]for _ in range(n)]
        w=weights(rows)
        for c in ('C','G','D'):
            a=sum(v for r,v in zip(rows,w)if r['chord']==c and r['group']=='one');b=sum(v for r,v in zip(rows,w)if r['chord']==c and r['group']=='many');self.assertAlmostEqual(a,b)
        self.assertAlmostEqual(w.mean(),1)

    def test_kernel_fit_handles_unknown_and_missing_without_pickle(self):
        rng=np.random.default_rng(581);x=np.repeat(np.eye(4,SIZE)*3,4,axis=0)+rng.normal(0,.02,(16,SIZE));rows=[{'chord':c,'corpus':'public','instructor_id':'unknown','group':str(i)}for c in ('C','G','D','unknown')for i in range(4)]
        state=fit_state(x,rows,'rbf4',1.,.01);p=predict(x,state,np.ones(16,bool));np.testing.assert_array_equal(p.argmax(1),np.repeat(np.arange(4),4));np.testing.assert_allclose(p.sum(1),1)
        missing=predict(x[:1],state,np.array([False]));np.testing.assert_array_equal(missing,[[0,0,0,1]])
        np.testing.assert_allclose(distance(x,x).diagonal(),0,atol=1e-12)
        with tempfile.TemporaryDirectory()as d:
            path=Path(d)/'model.npz';np.savez(path,**state);np.testing.assert_allclose(predict(x,load_state(path)),p)
            state['std'][0]=0;np.savez(path,**state)
            with self.assertRaises(ValueError):load_state(path)

    def test_linear_control_and_missing_hold_denominator(self):
        rng=np.random.default_rng(5);x=np.repeat(np.eye(3,SIZE)*3,3,axis=0)+rng.normal(0,.01,(9,SIZE));rows=[{'chord':c,'corpus':'public','instructor_id':'x','group':str(i)}for c in ('C','G','D')for i in range(3)]
        state=fit_state(x,rows,'linear3',0,.1);np.testing.assert_array_equal(predict(x,state).argmax(1),np.repeat(np.arange(3),3))
        hold=[{'chord':'C','hold_id':'same'}]*2;metric=hold_metrics(hold,np.array([[.9,.1,0,0],[0,0,0,1]]));self.assertEqual(metric['per_class']['C']['correct'],0);self.assertEqual(metric['target_total'],1)

    def test_C_rescue_preserves_existing_C_and_disabled_threshold(self):
        rgb=np.array([[.6,.3,.1],[.1,.8,.1]]);p=np.array([[1.,0,0,0],[.99,.01,0,0]])
        out,use=rescue(rgb,p,[True,True],.95);np.testing.assert_array_equal(out[0],rgb[0]);self.assertEqual(use.tolist(),[False,True])
        out,use=rescue(rgb,p,[True,True],1.01);np.testing.assert_array_equal(out,rgb);self.assertFalse(use.any())


if __name__=='__main__':unittest.main()
