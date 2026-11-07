import copy
import csv
import cv2
import argparse
import contextlib
import io
import json
from unittest.mock import patch
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
from supervised_model import LABELS, PREPROCESS, ARCHITECTURE, prepare_rgb, normalized
from supervised_train import validate_rows, sample_weights, evaluate


def rows_for(instructors=('a', 'b'), split='train', holds=1):
    return [dict(frame_id=f'{instructor}_{chord}_{hold}_{frame}', hold_id=f'{instructor}_{chord}_{hold}',
                 instructor_id=instructor, source_id=instructor, setup_id=instructor, chord=chord,
                 split=split, seconds=100 * LABELS.index(chord) + 3 * hold + frame)
            for instructor in instructors for chord in LABELS for hold in range(holds) for frame in range(2)]


class SupervisedDataTests(unittest.TestCase):
    def test_aspect_and_rgb_preserved(self):
        crop = np.zeros((20, 40, 3), np.uint8); crop[:] = (0, 0, 255)
        result = prepare_rgb(crop)
        self.assertEqual(result.shape, (224, 224, 3))
        np.testing.assert_array_equal(result[56:168], np.broadcast_to([255, 0, 0], (112, 224, 3)))
        np.testing.assert_array_equal(result[:56], np.broadcast_to(PREPROCESS['padding_rgb'], (56, 224, 3)))
        values = normalized(result[None])
        self.assertEqual(values.shape, (1, 3, 224, 224))
        np.testing.assert_allclose(values[0, :, 60, 1], (np.array([1, 0, 0]) - PREPROCESS['mean']) / PREPROCESS['std'], atol=1e-6)
        self.assertTrue(np.isfinite(values).all())
        for invalid in (None, np.zeros((0, 2, 3), np.uint8), crop.astype(float), crop[:, :, 0]):
            with self.assertRaises(ValueError): prepare_rgb(invalid)

    def test_group_isolation_and_hold_integrity(self):
        rows = rows_for() + rows_for(('c',), 'external', 5)
        self.assertEqual(validate_rows(rows), ['a', 'b'])
        for key, value in [('instructor_id', 'a'), ('source_id', 'a'), ('hold_id', rows[0]['hold_id']), ('frame_id', rows[0]['frame_id'])]:
            bad = copy.deepcopy(rows); bad[-1][key] = value
            with self.assertRaises(ValueError): validate_rows(bad)
        with self.assertRaises(ValueError): validate_rows(rows_for(('c',), 'external', 4))
        bad = rows_for(); bad[1]['chord'] = 'G'
        with self.assertRaises(ValueError): validate_rows(bad)

    def test_hierarchical_weighting(self):
        rows = rows_for(('a',)) + rows_for(('b',), holds=2)
        rows.pop()  # One hold has a single sampled frame.
        weights = sample_weights(rows)
        self.assertAlmostEqual(float(weights.sum()), len(rows), places=5)
        for instructor in ('a', 'b'):
            for chord in LABELS:
                total = sum(w for w, r in zip(weights, rows) if r['instructor_id'] == instructor and r['chord'] == chord)
                self.assertAlmostEqual(float(total), len(rows) / 6, places=5)
        with self.assertRaises(ValueError): sample_weights([r for r in rows if r['chord'] != 'D'])

    def test_equal_hold_metrics_and_label_tie(self):
        rows = rows_for(('a',))
        p = np.eye(3)[[0, 1, 1, 1, 2, 2]]
        result = evaluate(rows, p)
        self.assertEqual(result['hold']['n'], 3)
        self.assertEqual(result['hold']['accuracy'], 1.)  # C/G tie chooses C, not class frequency.
        self.assertEqual(result['frame']['accuracy'], 5 / 6)
        self.assertEqual(result['hold']['recall'], {'C': 1., 'G': 1., 'D': 1.})
        with self.assertRaises(ValueError): evaluate(rows, np.ones((6, 3)))

    def test_optional_neural_video_path_without_torch(self):
        from predict import run
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); video = root / 'fixture.avi'; model = root / 'fixture.pt'
            model.write_bytes(b'mocked loader fixture')
            frame = np.zeros((64, 64, 3), np.uint8); frame[:, 32:] = 255
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 64))
            self.assertTrue(writer.isOpened())
            for _ in range(3): writer.write(frame)
            writer.release()
            with patch('supervised_model.ChordPredictor') as mocked, contextlib.redirect_stdout(io.StringIO()):
                predictor = mocked.return_value
                predictor.labels = LABELS; predictor.metadata = {'fixture': True}
                predictor.predict_bgr.return_value = ('C', .8, np.array([.8, .1, .1]))
                result = run(video, root / 'out', model, (0, 0, 1, 1), window=1)
            self.assertEqual(result['frames'], 3); self.assertEqual(result['accepted_frames'], 3)
            self.assertEqual(result['model_type'], 'supervised_mobilenet_v2')
            with (root / 'out/predictions.csv').open() as stream:
                records = list(csv.DictReader(stream))
            self.assertEqual(len(records), 3)
            self.assertEqual(set(records[0]), {'seconds', 'raw_chord', 'smoothed_chord', 'uncalibrated_max_softmax'})
            self.assertEqual({r['raw_chord'] for r in records}, {'C'})
            self.assertIn('Reference fingerings', (root / 'out/reference_tabs.txt').read_text())
            self.assertTrue((root / 'out/annotated.mp4').stat().st_size > 0)


@unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'Optional Torch training environment')
class SupervisedTorchTests(unittest.TestCase):
    def test_safe_checkpoint_and_inference_consistency(self):
        import torch
        from supervised_model import new_network, load_checkpoint, ChordPredictor
        torch.set_num_threads(2)
        torch.manual_seed(581)
        model = new_network().eval()
        meta = {'architecture': ARCHITECTURE, 'labels': list(LABELS), 'preprocessing': PREPROCESS,
                'stage': 'frozen', 'input': 'hand'}
        crop = np.random.default_rng(4).integers(0, 256, (41, 82, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fixture.pt'
            torch.save({'metadata': meta, 'state_dict': model.state_dict()}, path)
            predictor = ChordPredictor(path)
            label, score, p = predictor.predict_bgr(crop)
            with torch.inference_mode():
                expected = model(torch.from_numpy(normalized(prepare_rgb(crop)[None]))).softmax(1)[0].numpy()
            np.testing.assert_array_equal(p, expected)
            self.assertEqual(label, LABELS[int(expected.argmax())]); self.assertEqual(score, float(expected.max()))
            bad = copy.deepcopy(meta); bad['labels'] = ['G', 'C', 'D']
            torch.save({'metadata': bad, 'state_dict': model.state_dict()}, path)
            with self.assertRaises(ValueError): load_checkpoint(path)
            bad = copy.deepcopy(meta); bad['input'] = 'context'
            torch.save({'metadata': bad, 'state_dict': model.state_dict()}, path)
            with self.assertRaises(ValueError): ChordPredictor(path)

    def test_cached_prefix_and_training_keep_batchnorm_fixed(self):
        import torch
        from supervised_model import new_network
        from supervised_train import cached_features, train_stage, cpu_state
        torch.set_num_threads(2); torch.manual_seed(581)
        model = new_network().eval()
        images = np.random.default_rng(3).integers(0, 256, (6, 224, 224, 3), dtype=np.uint8)
        prefix, pooled = cached_features(model, images)
        with torch.inference_mode():
            direct = model(torch.from_numpy(normalized(images)))
            cached = model.classifier(pooled)
        torch.testing.assert_close(cached, direct, rtol=1e-5, atol=1e-6)
        before = cpu_state(model)
        rows = rows_for(('a',))
        states, preds, losses = train_stage(model, prefix, rows, (1,), 'finetuned', 581, prefix)
        self.assertEqual(preds[1].shape, (6, 3)); self.assertTrue(np.isfinite(losses[0]['weighted_cross_entropy']))
        after = states[1]
        for key in before:
            if 'running_' in key or 'num_batches_tracked' in key or key.startswith('features.0.'):
                torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
        self.assertFalse(torch.equal(before['classifier.weight'], after['classifier.weight']))

    def test_synthetic_fit_to_score_with_external_isolation(self):
        import torch
        from torchvision.models import mobilenet_v2
        import supervised_train as runner
        from supervised_model import sha256
        rows = rows_for(('a', 'b', 'c', 'd')) + rows_for(('e',), 'external', 5)
        rng = np.random.default_rng(5)
        images = rng.integers(0, 256, (len(rows), 224, 224, 3), dtype=np.uint8)
        features = rng.random((len(rows), 512), dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / 'manifest.json'; manifest.write_text(json.dumps(rows))
            inputs = root / 'inputs.npz'
            np.savez(inputs, hand=images, context=images, appearance_hand=features, appearance_context=features)
            weights = root / 'random_fixture.pt'
            torch.save(mobilenet_v2(weights=None).state_dict(), weights)
            args = argparse.Namespace(output=root / 'fit', inputs=inputs, manifest=manifest, weights=weights,
                                      weights_sha256=sha256(weights), seed=581, budgets=None)
            real_cache = runner.cached_features
            def train_only_cache(model, selected):
                np.testing.assert_array_equal(selected, images[:24])
                return real_cache(model, selected)
            with patch.object(runner, 'FROZEN_EPOCHS', (1,)), patch.object(runner, 'TUNE_EPOCHS', (1,)), \
                 patch.object(runner, 'cached_features', side_effect=train_only_cache), contextlib.redirect_stdout(io.StringIO()):
                runner.fit(args)
            selection = json.loads((root / 'fit/selection.json').read_text())
            self.assertEqual(selection['hand']['frozen_epoch'], 1)
            with self.assertRaises(FileExistsError): runner.fit(args)
            args = argparse.Namespace(output=root / 'score', inputs=inputs, manifest=manifest, fit=root / 'fit', split='external')
            with contextlib.redirect_stdout(io.StringIO()): runner.score(args)
            results = json.loads((root / 'score/metrics.json').read_text())
            self.assertEqual(len(results), 9)
            for result in results.values():
                self.assertEqual(result['hold']['n'], 15)
                self.assertEqual(result['frame']['n'], 30)
            with self.assertRaises(FileExistsError): runner.score(args)

            from predict import run
            video = root / 'demo.avi'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 64))
            self.assertTrue(writer.isOpened())
            for i in range(3): writer.write(cv2.resize(images[i, ..., ::-1], (64, 64)))
            writer.release()
            with contextlib.redirect_stdout(io.StringIO()):
                result = run(video, root / 'demo', root / 'fit/hand_finetuned.pt', (0, 0, 1, 1), window=1, min_vote=0)
            self.assertEqual(result['frames'], 3); self.assertEqual(result['accepted_frames'], 3)
            self.assertEqual(result['supported_chords'], list(LABELS))
            self.assertTrue((root / 'demo/timeline.json').exists())


if __name__ == '__main__': unittest.main()
