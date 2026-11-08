import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from supervised_model import sha256
from transformer_chords import TransformerPredictor, source_files, verify_source
from transformer_experiment import choose, nonregression

HAS_TORCH = importlib.util.find_spec('torch') is not None


def candidate(c, g, d, **extra):
    return {'feature':'cls','c_weight':1,'epoch':10,'alpha':1.,
        'metrics':{'hold':{'correct_per_class':{'C':c,'G':g,'D':d},'macro_f1':(c+g+d)/30}},**extra}


class TransformerSafetyTests(unittest.TestCase):
    def test_reference_hash_allows_git_newlines_but_rejects_changed_predictions(self):
        from transformer_experiment import csv_digest_matches
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'predictions.csv';p.write_bytes(b'prediction,p_C\r\nC,0.8\r\n');digest=sha256(p)
            p.write_bytes(b'prediction,p_C\nC,0.8\n');self.assertTrue(csv_digest_matches(p,digest))
            p.write_bytes(b'prediction,p_C\nC,0.9\n');self.assertFalse(csv_digest_matches(p,digest))

    def test_selection_cannot_trade_away_g_or_d_for_c(self):
        base=candidate(1,9,10)['metrics']
        got=choose([candidate(10,8,10),candidate(4,9,10),candidate(8,9,9)],base)
        self.assertEqual(got['metrics']['hold']['correct_per_class']['C'],4)
        self.assertTrue(got['cv_gd_guard_passed'])
        failed=choose([candidate(10,8,10)],base)
        self.assertFalse(failed['cv_gd_guard_passed'])

    def test_one_class_regression_on_any_split_fails_guard(self):
        def result(matrix):
            return {s:{level:{'confusion_matrix':matrix}} for s,level in [('external','hold'),('secondary','frame'),('hf_test','frame')]}
        baseline=result([[0,1,1,0],[0,2,0,0],[0,0,2,0]])
        improved=result([[1,1,0,0],[0,2,0,0],[0,0,2,0]])
        self.assertTrue(nonregression(baseline,improved)['passed'])
        improved['secondary']['frame']['confusion_matrix']=[[1,1,0,0],[0,2,0,0],[1,0,1,0]]
        guard=nonregression(baseline,improved)
        self.assertFalse(guard['passed']);self.assertFalse(guard['splits']['secondary']['gd_nonregression'])

    def test_source_pinning_detects_modification_and_unsafe_zip(self):
        import transformer_chords as t
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);archive=root/'dinov2_source.zip'
            with zipfile.ZipFile(archive,'w') as z:z.writestr('official/example.py','x=1\n')
            with patch.object(t,'SOURCE_SHA',sha256(archive)):
                files=source_files(root);(root/'source/official').mkdir(parents=True);p=root/'source/official/example.py';p.write_text('x=1\n')
                verify_source(root,files);p.write_text('x=2\n')
                with self.assertRaises(ValueError):verify_source(root,files)
            with zipfile.ZipFile(archive,'w') as z:z.writestr('../escape.py','bad')
            with patch.object(t,'SOURCE_SHA',sha256(archive)):
                with self.assertRaises(ValueError):source_files(root)

    def test_bad_checkpoint_rejected_without_loading_source(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad.npz';np.savez(p,mean=np.zeros(3),std=np.zeros(3),weight=np.zeros((3,3)),bias=np.zeros(3),metadata=np.array('{}'))
            with self.assertRaises(ValueError):TransformerPredictor(p)


@unittest.skipUnless(HAS_TORCH,'Optional Torch environment')
class TransformerTrainingTests(unittest.TestCase):
    def test_head_learning_and_c_weighting_do_not_change_normalization(self):
        from transformer_experiment import train_head
        from ta_chords_experiment import probabilities
        rows=[{'split':'train','corpus':'one','instructor_id':'one','chord':c,'group':c+str(i)} for i in range(20) for c in ('C','G','D')]
        x=np.eye(3,dtype=np.float32)[[('C','G','D').index(r['chord']) for r in rows]]
        a=train_head(x,rows,(10,30),1);b=train_head(x,rows,(30,),2)[30]
        losses=[-float(np.log(probabilities(x,s)[np.arange(len(rows)),x.argmax(1)]).mean()) for s in a.values()]
        self.assertLess(losses[1],losses[0]);np.testing.assert_array_equal(a[30]['mean'],b['mean']);np.testing.assert_array_equal(a[30]['std'],b['std'])
        self.assertFalse(np.array_equal(a[30]['weight'],b['weight']))
        with self.assertRaises(ValueError):train_head(x,[{**r,'split':'external'} for r in rows],(1,),1)

    def test_fit_holds_out_whole_instructor_and_never_loads_evaluation_features(self):
        import transformer_experiment as t
        rows=[{'split':'train','view':0,'corpus':'tutorial','instructor_id':person,'chord':c,'group':person+c,
               'hold_id':person+c,'frame_id':person+c} for person in ('a','b','c','d') for c in ('C','G','D')]
        x=np.ones((12,768),np.float32);calls=[]
        def fake(values,selected,epochs,c_weight):
            calls.append({r['instructor_id'] for r in selected});self.assertTrue(all(r['split']=='train' for r in selected))
            return {1:{'mean':np.zeros(values.shape[1],np.float32),'std':np.ones(values.shape[1],np.float32),'weight':np.zeros((3,values.shape[1]),np.float32),'bias':np.zeros(3,np.float32)}}
        with tempfile.TemporaryDirectory() as d:
            with patch.object(t,'load_encoded',return_value=(rows,x,{})) as loader,patch.object(t,'reference_predictions',return_value=np.tile([1,0,0],(12,1))),patch.object(t,'train_head',side_effect=fake),patch.object(t,'FEATURES',('cls',)),patch.object(t,'C_WEIGHTS',(1,)),patch.object(t,'EPOCHS',(1,)):
                t.fit('training','features',Path(d)/'fit')
                self.assertEqual(loader.call_args.args[-1],'train');self.assertEqual(loader.call_count,1)
                self.assertTrue((Path(d)/'fit/transformer.npz').exists());self.assertTrue((Path(d)/'fit/blend.npz').exists())
        self.assertEqual([len(v) for v in calls],[3,3,3,3,4,4])

    def test_feature_extraction_combines_cls_and_mean_patch(self):
        import torch
        from transformer_chords import image_features
        class Encoder:
            def forward_features(self,x):
                return {'x_norm_clstoken':torch.ones(len(x),384),'x_norm_patchtokens':torch.full((len(x),4,384),2.)}
        actual=image_features(Encoder(),np.zeros((2,224,224,3),np.uint8))
        np.testing.assert_array_equal(actual[:,:384],1);np.testing.assert_array_equal(actual[:,384:],2)


if __name__=='__main__':unittest.main()
