import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import hf_chords_experiment as runner
from supervised_model import sha256


def fixture(root):
    rows = []
    rng = np.random.default_rng(47)
    for split in ('train', 'valid', 'test'):
        for chord in ('C', 'G', 'D'):
            for n in range(2 if split == 'train' else 1):
                remote = f'{split}/{chord}/{chord}_{split}_{n}.rf.original.png'
                path = root / remote; path.parent.mkdir(parents=True, exist_ok=True)
                assert cv2.imwrite(str(path), rng.integers(0, 256, (32, 48, 3), dtype=np.uint8))
                rows.append({'path': str(path), 'remote': remote, 'chord': chord, 'split': split, 'sha256': sha256(path)})
    return rows


class PreparationTests(unittest.TestCase):
    def test_capture_sequence_has_one_training_group(self):
        self.assertEqual(runner.training_group('frame_2024-07-17 03:18:21_0000.jpg'),
                         runner.training_group('frame_2024-07-17 03:18:22_0010.jpg'))
        self.assertNotEqual(runner.training_group('C10_jpg'), runner.training_group('C11_jpg'))

    def test_deduplicates_before_training_and_preserves_test(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); rows = fixture(root)
            valid = next(r for r in rows if r['split'] == 'valid' and r['chord'] == 'C')
            rows[1].update(path=valid['path'], sha256=valid['sha256'])
            manifest = root / 'download.json'; manifest.write_text(json.dumps(rows))
            with contextlib.redirect_stdout(io.StringIO()): runner.prepare(manifest, root / 'data')
            kept, images, _, audit = runner.load_data(root / 'data')
            self.assertEqual(len(kept), 11); self.assertEqual(len(audit['removed']), 1)
            self.assertEqual(audit['removed'][0]['split'], 'train')
            self.assertEqual(images.shape, (11, 224, 224, 3))
            with self.assertRaises(FileExistsError): runner.prepare(manifest, root / 'data')
            (root / 'data/manifest.json').write_text('[]')
            with self.assertRaises(ValueError): runner.load_data(root / 'data')

    def test_rejects_conflicting_labels_and_invalid_scores(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); rows = fixture(root)
            rows[2].update(path=rows[0]['path'], sha256=rows[0]['sha256'])
            manifest = root / 'download.json'; manifest.write_text(json.dumps(rows))
            with self.assertRaises(ValueError): runner.prepare(manifest, root / 'data')
        with self.assertRaises(ValueError): runner.image_metrics([{'chord': 'C'}], [[float('nan'), 0, 0]])


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Optional Torch training environment')
class TrainingTests(unittest.TestCase):
    def test_fit_excludes_test_forward_passes_and_exports_loadable_model(self):
        import torch
        from torchvision.models import mobilenet_v2
        from supervised_model import ChordPredictor
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); manifest = root / 'download.json'; manifest.write_text(json.dumps(fixture(root)))
            with contextlib.redirect_stdout(io.StringIO()): runner.prepare(manifest, root / 'data')
            rows, images, _, _ = runner.load_data(root / 'data')
            permitted = [images[[i for i, r in enumerate(rows) if r['split'] == s]] for s in ('train', 'valid')]
            cache = runner.cached_features; calls = []
            def checked_cache(model, values):
                np.testing.assert_array_equal(values, permitted[len(calls)]); calls.append(len(values))
                return cache(model, values)
            weights = root / 'weights.pt'; torch.save(mobilenet_v2(weights=None).state_dict(), weights)
            with patch.object(runner, 'HEAD_EPOCHS', (1,)), patch.object(runner, 'TAIL_EPOCHS', (1,)), \
                 patch.object(runner, 'cached_features', side_effect=checked_cache), contextlib.redirect_stdout(io.StringIO()):
                runner.fit(root / 'data', weights, sha256(weights), root / 'fit')
                runner.score(root / 'data', root / 'fit', root / 'score')
            self.assertEqual(calls, [6, 3])
            result = json.loads((root / 'score/metrics.json').read_text())
            self.assertEqual(len(result), 6)
            self.assertTrue(all(v['image']['n'] == 3 for v in result.values()))
            predictor = ChordPredictor(root / 'fit/finetuned.pt')
            chord, score, p = predictor.predict_bgr(np.full((24, 48, 3), 100, np.uint8))
            self.assertIn(chord, ('C', 'G', 'D')); self.assertTrue(np.isfinite(p).all())
