import copy
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import online_experiment as online


class OnlineExperimentTests(unittest.TestCase):
    def setUp(self):
        self.rows = json.loads((online.ROOT / 'data/online_pilot/protocol.json').read_text())['intervals']

    def test_protocol_keeps_instructors_and_originals_in_one_split(self):
        online.validate_protocol(self.rows)
        revised = json.loads((online.ROOT / 'data/online_pilot/protocol_v2.json').read_text())
        online.validate_protocol(revised['intervals'])
        aligned = json.loads((online.ROOT / 'data/online_pilot/protocol_v3.json').read_text())
        self.assertEqual(aligned['intervals'], revised['intervals'])
        for field in ('creator_group', 'source_group', 'video'):
            with self.subTest(field=field):
                rows = copy.deepcopy(self.rows)
                rows[-1][field] = rows[0][field]
                with self.assertRaisesRegex(ValueError, 'crosses splits'):
                    online.validate_protocol(rows)

    def test_rejects_class_dependent_crop_and_invalid_interval(self):
        rows = copy.deepcopy(self.rows)
        rows[1]['tight_roi'][0] = .70
        with self.assertRaisesRegex(ValueError, 'shared across chords'):
            online.validate_protocol(rows)
        for start, end in ((-1, 2), (2, 1), (0, float('nan'))):
            rows = copy.deepcopy(self.rows)
            rows[0].update(start=start, end=end)
            with self.assertRaisesRegex(ValueError, 'Invalid interval'):
                online.validate_protocol(rows)

    def test_reencoded_pixel_copy_is_rejected_and_sources_are_hashed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'first.avi'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 64))
            self.assertTrue(writer.isOpened())
            rng = np.random.default_rng(9)
            for _ in range(6):
                writer.write(rng.integers(0, 256, (64, 64, 3), np.uint8))
            writer.release()
            shutil.copyfile(video, root / 'renamed.avi')
            rows = []
            for split, name in (('train', 'first.avi'), ('valid', 'renamed.avi')):
                rows.append({**self.rows[0], 'video': name, 'split': split, 'start': 0., 'end': .5})
            with patch.object(online, 'ROOT', root):
                plain_samples, plain, _ = online.extract(rows[:1])
                hog_samples, with_hog, _ = online.extract(rows[:1], hog=True)
                self.assertEqual(plain_samples, hog_samples)
                self.assertEqual(set(with_hog) - set(plain), {'tight_hog'})
                self.assertEqual(with_hog['tight_hog'].shape, (1, 1764))
                for name in plain:
                    np.testing.assert_array_equal(plain[name], with_hog[name])
                with self.assertRaisesRegex(ValueError, 'decoded frame crosses splits'):
                    online.extract(rows)
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                online.check_source(video, {'sha256': '0' * 64})

    def test_download_rejects_bad_partial_and_valid_retry_succeeds(self):
        payload = b'verified source fixture'
        source = {'video': 'fixture.mp4', 'download_url': 'https://example.test/fixture',
                  'sha256': hashlib.sha256(payload).hexdigest()}
        with tempfile.TemporaryDirectory() as tmp, patch.object(online, 'ROOT', Path(tmp)):
            dest = Path(tmp) / source['video']
            existing_partial = Path(tmp) / 'fixture.partial'
            existing_partial.write_bytes(b'keep existing file')
            with patch.object(online.urllib.request, 'urlopen', return_value=io.BytesIO(b'wrong bytes')):
                with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                    online.download_sources([source])
            self.assertFalse(dest.exists())
            self.assertEqual(list(Path(tmp).glob('fixture.mp4.*.partial')), [])
            self.assertEqual(existing_partial.read_bytes(), b'keep existing file')
            with patch.object(online.urllib.request, 'urlopen', return_value=io.BytesIO(payload)):
                online.download_sources([source])
            self.assertEqual(dest.read_bytes(), payload)
            self.assertEqual(list(Path(tmp).glob('fixture.mp4.*.partial')), [])

    def test_existing_corrupt_source_is_preserved_and_not_downloaded_over(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(online, 'ROOT', Path(tmp)):
            dest = Path(tmp) / 'fixture.mp4'
            dest.write_bytes(b'existing user file')
            source = {'video': dest.name, 'download_url': 'https://example.test/fixture',
                      'sha256': hashlib.sha256(b'expected bytes').hexdigest()}
            with patch.object(online.urllib.request, 'urlopen') as request:
                with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                    online.download_sources([source])
            request.assert_not_called()
            self.assertEqual(dest.read_bytes(), b'existing user file')

    def test_single_chord_source_scores_keep_existing_schema(self):
        samples = [{'split': split, 'chord': chord, 'source_group': chord}
                   for split in ('train', 'valid') for chord in online.LABELS]
        features = np.tile(np.eye(3, dtype=np.float32), (2, 1))
        result, predictions = online.evaluate(samples, features)
        self.assertEqual(predictions, list(online.LABELS))
        self.assertEqual(result, {'n': 3, 'accuracy': 1., 'macro_f1': 1.,
            'labels': ['G', 'C', 'D'], 'prediction_columns': ['G', 'C', 'D', 'unknown'],
            'confusion_matrix': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
            'per_class_f1': {'G': 1., 'C': 1., 'D': 1.},
            'sources': [{'source_group': c, 'truth': c, 'majority_prediction': c} for c in online.LABELS],
            'source_majority_accuracy': 1.})

    def test_multi_chord_recording_keeps_frame_scores_without_false_source_truth(self):
        truth = ['G'] + ['C'] * 10 + ['D']
        samples = [{'split': 'train', 'chord': c, 'source_group': 'training'} for c in online.LABELS]
        samples += [{'split': 'valid', 'chord': c, 'source_group': 'progression'} for c in truth]
        features = np.eye(3, dtype=np.float32)[[online.LABELS.index(r['chord']) for r in samples]]
        result, predictions = online.evaluate(samples, features)
        self.assertEqual(predictions, truth)
        self.assertEqual(result['accuracy'], 1.)
        self.assertEqual(result['macro_f1'], 1.)
        self.assertIsNone(result['source_majority_accuracy'])
        self.assertIn('Not applicable', result['source_majority_note'])
        self.assertEqual(result['sources'], [{'source_group': 'progression', 'truth': None,
            'truth_labels': ['G', 'C', 'D'], 'majority_prediction': 'C'}])

    def test_alignment_maps_fretboard_corners_and_preserves_identity_view(self):
        shape = (192, 256, 3)
        target = np.float32([[56, 56], [200, 56], [200, 120], [56, 120]])
        identity_quad = target / [256, 192]
        frame = np.random.default_rng(3).integers(0, 256, shape, np.uint8)
        np.testing.assert_array_equal(online.align_fretboard(frame, identity_quad), frame)
        skewed = np.float32([[.2, .2], [.85, .3], [.8, .7], [.15, .55]])
        matrix = online.alignment_matrix(skewed, shape)
        mapped = cv2.perspectiveTransform((skewed * [256, 192]).astype(np.float32)[None], matrix)[0]
        np.testing.assert_allclose(mapped, target, atol=1e-4)

    def test_alignment_rejects_bad_geometry_and_missing_source_anchors(self):
        valid = np.float32([[.2, .2], [.8, .2], [.8, .6], [.2, .6]])
        for quad in (valid[[0, 2, 1, 3]], valid[::-1], valid[:3], valid * float('nan'), valid - 1,
                     [[.2, .2], [.4, .2], [.6, .2], [.8, .2]]):
            with self.subTest(quad=quad):
                with self.assertRaises(ValueError):
                    online.align_fretboard(np.zeros((20, 30, 3), np.uint8), quad)
        with self.assertRaises(KeyError):
            online.extract(self.rows, {'quads': {}})

    def test_hog_flat_image_is_finite_and_zero(self):
        features = online.hog_features(np.full((32, 48, 3), 128, np.uint8))
        self.assertEqual(features.shape, (1764,))
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(np.count_nonzero(features), 0)

    def test_hog_distinguishes_edge_direction_but_ignores_contrast_sign(self):
        vertical = np.zeros((64, 64, 3), np.uint8)
        vertical[:, 32:] = 255
        horizontal = np.zeros_like(vertical)
        horizontal[32:] = 255
        v = online.hog_features(vertical)
        h = online.hog_features(horizontal)
        self.assertGreater(np.linalg.norm(v - h), 1.)
        np.testing.assert_allclose(v, online.hog_features(255 - vertical), atol=1e-6)

    def test_hog_rejects_invalid_input_and_non_boolean_setting(self):
        for image in (None, [], np.zeros((0, 4, 3), np.uint8), np.zeros((4, 4), np.uint8),
                      np.zeros((4, 4, 4), np.uint8), np.zeros((4, 4, 3), np.float32)):
            with self.subTest(image=image):
                with self.assertRaisesRegex(ValueError, 'uint8 BGR image'):
                    online.hog_features(image)
        with self.assertRaisesRegex(ValueError, 'hog must be true or false'):
            online.extract(self.rows, hog='true')

    def test_invalidated_protocol_is_rejected_before_extraction_or_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol = root / 'invalidated.json'
            protocol.write_text(json.dumps({'valid_for_evaluation': False, 'intervals': self.rows}))
            output = root / 'results'
            argv = ['online_experiment.py', '--protocol', str(protocol), '--output', str(output)]
            with patch('sys.argv', argv), patch.object(online, 'extract') as extract:
                with self.assertRaisesRegex(ValueError, 'marked invalid for evaluation'):
                    online.main()
            extract.assert_not_called()
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
