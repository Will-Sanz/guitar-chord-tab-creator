import unittest
import numpy as np
from core import normalize_landmarks, edge_features, knn, VoteFilter, metrics, reference_tab, UNKNOWN
from experiment import source_id

class CoreTests(unittest.TestCase):
    def test_translation_and_scale_invariant(self):
        p=np.random.default_rng(7).random((21,3))
        np.testing.assert_allclose(normalize_landmarks(p),normalize_landmarks(p*3+[5,8,2]),atol=1e-6)
    def test_bad_landmarks(self):
        for p in (np.zeros((21,3)),np.zeros((20,3)),np.full((21,3),np.nan)):
            with self.assertRaises(ValueError):normalize_landmarks(p)
    def test_knn_votes_and_distance_tie(self):
        label,vote,distance=knn(np.array([[0.],[1.],[2.]]),['C','D','D'],np.array([0.1]))
        self.assertEqual(label,'D');self.assertAlmostEqual(vote,2/3);self.assertAlmostEqual(distance,.1)
        self.assertEqual(knn(np.array([[0.],[2.]]),['G','C'],np.array([.1]),2)[0],'G')
    def test_knn_rejects_invalid(self):
        for x,y,q,k in [(np.zeros((0,2)),[],np.zeros(2),3),(np.zeros((1,2)),['C'],np.zeros(3),3),(np.zeros((1,2)),['C'],np.zeros(2),0)]:
            with self.assertRaises(ValueError):knn(x,y,q,k)
    def test_filter_is_causal_and_clears_missing(self):
        f=VoteFilter(3)
        self.assertEqual([f.update(x) for x in ['C','C','G','G',UNKNOWN,'D']],['C','C','C','G',UNKNOWN,'D'])
    def test_filter_tie_uses_recent(self):
        f=VoteFilter(2);f.update('C');self.assertEqual(f.update('G'),'G')
    def test_metrics_count_missing_as_error(self):
        m=metrics(['C','D','C'],['C',UNKNOWN,'D'],labels=('C','D'))
        self.assertAlmostEqual(m['accuracy'],1/3)
        self.assertEqual(m['confusion_matrix'],[[1,1,0],[0,0,1]])
        self.assertAlmostEqual(m['macro_f1'],1/3)
    def test_metric_invalid_inputs(self):
        for truth,pred in [([],[]),(['C'],[]),(['Q'],['C'])]:
            with self.assertRaises(ValueError):metrics(truth,pred)
    def test_edges_blank_and_step(self):
        p=np.zeros((21,3));p[:,0]=np.linspace(.1,.9,21);p[:,1]=np.linspace(.1,.9,21)
        im=np.zeros((100,100,3),np.uint8)
        f,e=edge_features(im,p);self.assertEqual(f.shape,(64,));self.assertEqual(f.sum(),0)
        im[:,50:]=255
        f,e=edge_features(im,p);self.assertGreater(e.sum(),0);self.assertAlmostEqual(float(np.linalg.norm(f)),1,places=5)
    def test_reference_tab_order(self):
        self.assertEqual(reference_tab('C').splitlines()[0],'e|--0--')
        self.assertEqual(reference_tab('C').splitlines()[-1],'E|--x--')
        self.assertEqual(reference_tab(UNKNOWN),'')
    def test_augmentations_have_same_source(self):
        self.assertEqual(source_id('train/C/C123_jpg.rf.abc.jpg'),source_id('test/C/C123_jpg.rf.xyz.jpg'))

if __name__=='__main__':unittest.main()
