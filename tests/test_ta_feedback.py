import importlib.util
import json
from pathlib import Path
import queue
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from chord_geometry import affine_view, finger_features, fit_line_axis, semantic_features, transform_points
from live_relationships import RelationshipPredictor, put_latest
from ta_chords_experiment import grouped_metrics, hierarchical_weights, variant_features

HAS_TORCH = importlib.util.find_spec('torch') is not None


class GeometryTests(unittest.TestCase):
    def test_affine_keeps_corners_and_point_alignment(self):
        image = np.zeros((96, 96, 3), np.uint8); image[45:50, 45:50] = 255
        for angle in (-18, 0, 18):
            result, m = affine_view(image, angle, .9, [1, -1])
            corners = transform_points([[0, 0], [0, 95], [95, 0], [95, 95]], m)
            self.assertGreaterEqual(corners.min(), -1e-6); self.assertLessEqual(corners.max(), 95.000001)
            point = transform_points([[47, 47]], m)[0].round().astype(int)
            self.assertGreater(result[point[1], point[0]].mean(), 100)
        with self.assertRaises(ValueError): affine_view(image, 0, 1.1, [0, 0])

    def test_fingers_invariant_to_rotation_translation_scale(self):
        p = np.random.default_rng(3).normal(size=(21, 2)) * 20
        a = .7; rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        np.testing.assert_allclose(finger_features(p), finger_features(p @ rotation * 3 + [500, -20]), atol=1e-5)
        self.assertEqual(semantic_features(None, np.zeros((224,224,3),np.uint8)).sum(), 0)

    def test_line_fitting_on_synthetic_board(self):
        image = np.zeros((224, 224, 3), np.uint8)
        for y in range(40, 181, 25): cv2.line(image, (5, y), (219, y), (255,255,255), 1)
        for x in range(30, 220, 35): cv2.line(image, (x, 25), (x,195), (180,180,180), 1)
        axis, quality = fit_line_axis(image)
        self.assertGreater(abs(axis[0]), .98); self.assertGreater(quality, .3)
        self.assertIsNone(fit_line_axis(np.zeros_like(image)))

    def test_weights_do_not_reward_repeated_capture(self):
        rows = []
        for corpus, n in [('one', 1), ('many', 20)]:
            for c in ('C','G','D'):
                rows.extend({'corpus':corpus,'instructor_id':corpus,'chord':c,'group':c} for _ in range(n))
        w = hierarchical_weights(rows)
        self.assertAlmostEqual(float(w.sum()), len(rows), places=4)
        self.assertAlmostEqual(float(w[:3].sum()), float(w[3:].sum()), places=4)

    def test_missing_hand_is_counted_as_error(self):
        rows = [{'chord':'C','hold_id':'a'}, {'chord':'G','hold_id':'b'}]
        m = grouped_metrics(rows, np.array([[1,0,0],[0,1,0]]), np.array([True,False]))
        self.assertEqual(m['hold']['accuracy'], .5); self.assertEqual(m['hold']['coverage'], .5)
        self.assertEqual(m['hold']['confusion_matrix'][1][-1], 1)

    def test_latest_frame_queue_has_no_backlog(self):
        q = queue.Queue(maxsize=1)
        for i in range(100): put_latest(q, i)
        self.assertEqual(q.qsize(), 1); self.assertEqual(q.get_nowait(), 99)

    def test_safe_checkpoint_rejects_bad_std(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'bad.npz'
            np.savez(p, mean=np.zeros(2), std=np.zeros(2), weight=np.zeros((3,2)), bias=np.zeros(3),
                metadata=np.array(json.dumps({'variant':'finger_relationships','labels':['C','G','D']})))
            with self.assertRaises(ValueError): RelationshipPredictor(p)


@unittest.skipUnless(HAS_TORCH, 'Optional Torch environment')
class PoseAndFitTests(unittest.TestCase):
    def test_head_learns_with_grouped_augmented_views(self):
        from ta_chords_experiment import head_fit, probabilities
        rows = [{'corpus':'one','instructor_id':'one','chord':c,'group':c+str(i),
                 'original_frame_id':c+str(i),'frame_id':c+str(i)+str(v)}
                for i in range(15) for c in ('C','G','D') for v in range(4)]
        x = np.eye(3,dtype=np.float32)[[('C','G','D').index(r['chord']) for r in rows]]
        states = head_fit(x, rows, (10,30))
        losses = [-float(np.log(probabilities(x,s)[np.arange(len(rows)),x.argmax(1)]).mean()) for s in states.values()]
        self.assertLess(losses[1], losses[0])

    def test_unet_targets_decode_and_backward(self):
        import torch
        from hand_unet import network, targets, decode
        torch.set_num_threads(2)
        points = torch.ones(2,21,3)*20; points[:,:,2] = 2; points[:,0,2] = 0
        target, mask = targets(points)
        self.assertEqual(float(mask[:,0].sum()), 0)
        model = network(); pred = model(torch.rand(2,3,96,96))
        self.assertEqual(tuple(pred.shape), (2,21,48,48))
        ((pred-target).square()*mask).mean().backward()
        self.assertTrue(torch.isfinite(model.out.weight.grad).all())
        p = decode(target)
        self.assertLess(float(np.abs(p[:,:,0]-20).max()), 2.1)

    def test_fit_uses_training_rows_and_holds_out_whole_instructor(self):
        import ta_chords_experiment as t
        rows = [{'corpus':'tutorial','instructor_id':person,'chord':c,'group':person+c,
                 'hold_id':person+c,'frame_id':person+c,'view':0,'split':'train'}
                for person in ('a','b','c','d') for c in ('C','G','D')]
        x = np.random.default_rng(2).normal(size=(12,1280)).astype(np.float32)
        features = {'rgb':x,'mp':np.ones((12,76),np.float32),'unet':np.ones((12,76),np.float32)}
        calls = []
        def check(values, selected, epochs):
            people = {r['instructor_id'] for r in selected}; calls.append(people)
            self.assertTrue(all(r['split']=='train' for r in selected))
            return {1:{'mean':np.zeros(1280,np.float32),'std':np.ones(1280,np.float32),
                'weight':np.zeros((3,1280),np.float32),'bias':np.zeros(3,np.float32)}}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); data = root/'data'; data.mkdir()
            for k in ('rgb','mp','unet'): (data/f'train_{k}.json').write_text('{}')
            with patch.object(t,'load_features',return_value=(rows,features,{'manifest_sha256':'test'})), patch.object(t,'head_fit',side_effect=check), patch.object(t,'VARIANTS',('pooled_rgb',)), patch.object(t,'EPOCHS',(1,)):
                t.fit(data, root/'fit')
            self.assertTrue((root/'fit/selected.json').exists())
        self.assertEqual([len(c) for c in calls], [3,3,3,3,4])


if __name__ == '__main__': unittest.main()
