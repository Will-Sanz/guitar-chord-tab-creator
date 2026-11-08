import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from finger_fret_geometry import BoardCalibration, decode_verified_contacts, fret_position, track_board
from finger_fret_pose import SIZE, letterbox, peaks, point_counts


class CalibratedBoardTests(unittest.TestCase):
    def board(self):
        # Measured, deliberately nonuniform string centers; not six equal image bins.
        rows = [0, .7, 1.8, 2.9, 4.1, 5]
        xy = np.array([[[400, 40 + 15 * y], [100, 80 + 20 * y]] for y in rows])
        return BoardCalibration(xy, 5)

    def test_numbered_frets_and_measured_strings_survive_perspective(self):
        b = self.board()
        x = float((fret_position(2) + fret_position(3)) / 2)
        y = float(b.board_lines[2, :, 1].mean())
        point = b.project([[x, y]], b.to_image)[0]
        mapped = b.candidates(point, .01)
        self.assertEqual(mapped['cells'], [[2, 3]])
        self.assertFalse(mapped['contact_verified'])
        np.testing.assert_allclose(b.project([point], b.to_board)[0], [x, y], atol=1e-6)

    def test_uncertainty_at_wire_is_not_a_guessed_fret(self):
        b = self.board()
        point = b.project([[fret_position(2), 2]], b.to_image)[0]
        mapped = b.candidates(point, 2)
        self.assertEqual(mapped['status'], 'ambiguous')
        self.assertEqual({f for _, f in mapped['cells']}, {2, 3})
        self.assertEqual(b.candidates([-500, -500])['status'], 'outside')

    def test_mirror_uses_physical_order_and_bad_calibration_rejected(self):
        b = self.board(); mirrored = b.intersections.copy(); mirrored[:, :, 0] = 500 - mirrored[:, :, 0]
        m = BoardCalibration(mirrored, 5)
        p = b.project([[fret_position(2) * .8, 4.1]], b.to_image)[0]
        q = p.copy(); q[0] = 500 - q[0]
        self.assertEqual(b.candidates(p, .01)['cells'], m.candidates(q, .01)['cells'])
        broken = b.intersections.copy(); broken[[2, 3]] = broken[[3, 2]]
        with self.assertRaises(ValueError): BoardCalibration(broken, 5)
        with self.assertRaises(ValueError): BoardCalibration(np.zeros((6, 2, 2)), 5)

    def test_decoder_never_turns_landmark_or_missing_contact_into_press(self):
        cells = [[1, 3], [2, 2], [4, 1]]
        contacts = [{'contact_verified': True, 'status': 'candidate', 'cells': [p]} for p in cells]
        self.assertEqual(decode_verified_contacts(contacts), 'C')
        self.assertEqual(decode_verified_contacts(contacts[:2]), 'unknown')
        contacts[0]['contact_verified'] = False
        self.assertEqual(decode_verified_contacts(contacts), 'unknown')

    def test_board_tracking_checks_known_motion_and_rejects_blank(self):
        import cv2
        board = self.board(); image = np.zeros((200, 500), np.uint8)
        rng = np.random.default_rng(581)
        for x, y in rng.integers([110, 90], [300, 140], (100, 2)):
            cv2.circle(image, (int(x), int(y)), 2, 255, -1)
        matrix = np.float32([[1, 0, 4], [0, 1, -3]])
        shifted = cv2.warpAffine(image, matrix, image.shape[::-1])
        polygon = [[100, 80], [310, 80], [310, 150], [100, 150]]
        tracked, stats = track_board(image, shifted, board, polygon)
        self.assertIsNotNone(tracked); self.assertGreaterEqual(stats['inliers'], 12)
        np.testing.assert_allclose(tracked.intersections, board.intersections + [4, -3], atol=.2)
        blank = np.zeros_like(image)
        self.assertIsNone(track_board(blank, blank, board, polygon)[0])


class PointExtractionTests(unittest.TestCase):
    def test_semantic_features_use_relative_geometry_and_fail_on_missing_grid(self):
        from finger_fret_chords import geometry_features, predict
        strings = np.c_[np.full(6, 110), np.arange(6) * 8 + 20]
        frets = np.array([[90, 20], [70, 20], [50, 20]])
        fingers = np.array([[60, 28], [80, 36], [100, 52]])
        x, ok = geometry_features(fingers, frets, strings)
        self.assertTrue(ok)
        angle = .8; rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        transformed = [p @ rotation * 2 + [10, 50] for p in (fingers[::-1], frets, strings)]
        y, ok = geometry_features(*transformed)
        self.assertTrue(ok); np.testing.assert_allclose(x, y, atol=1e-5)
        _, ok = geometry_features(fingers, frets, strings[:-1]); self.assertFalse(ok)
        state = dict(mean=np.zeros(37), std=np.ones(37), weight=np.zeros((4, 37)), bias=np.array([10, 0, 0, 0]), threshold=.4)
        prediction, _ = predict(np.zeros((2, 37)), [True, False], state)
        self.assertEqual(prediction.tolist(), [0, 3])

    def test_letterbox_preserves_coordinate_transform(self):
        image = np.zeros((32, 64, 3), np.uint8); image[15:18, 31:34] = 255
        canvas, matrix = letterbox(image)
        point = matrix @ np.array([32, 16, 1])
        self.assertGreater(canvas[round(point[1]), round(point[0])].mean(), 200)
        self.assertEqual(canvas.shape, (SIZE, SIZE, 3))

    def test_peaks_and_one_to_one_matching_penalize_missing_and_duplicates(self):
        prob = np.zeros((SIZE, SIZE), np.float32); prob[10, 20] = .9; prob[30, 40] = .8
        pred = peaks(prob, .5, 4)
        self.assertEqual(pred.shape, (2, 3))
        self.assertEqual(point_counts(pred[:, :2], [[20, 10], [80, 80]], 3), [1, 1, 1])
        self.assertEqual(point_counts([[20, 10], [20, 10]], [[20, 10]], 3), [1, 1, 0])
        self.assertEqual(point_counts([], [[20, 10]], 3), [0, 0, 1])
        self.assertEqual(len(peaks(prob, .95, 4)), 0)

    def test_close_string_markers_are_not_suppressed_by_finger_spacing(self):
        prob = np.zeros((SIZE, SIZE), np.float32); prob[20, 20] = .9; prob[20, 23] = .8
        self.assertEqual(len(peaks(prob, .5, 6)), 1)
        self.assertEqual(len(peaks(prob, .5, 6, 1)), 2)

    def test_resolution_change_preserves_original_coordinates(self):
        from chord_geometry import transform_points
        from finger_fret_refine import extract
        rgb = np.zeros((63, 101, 3), np.uint8)
        _, a = letterbox(rgb); _, b = letterbox(rgb, 256)
        old = np.r_[a, [[0, 0, 1]]]; new = np.r_[b, [[0, 0, 1]]]
        to_base = (old @ np.linalg.inv(new))[:2]
        point = np.array([[102, 100]])
        expected = transform_points(point, to_base)
        maps = np.zeros((1, 3, 256, 256), np.float32); maps[0, :, 100, 102] = 1
        result = extract(maps, [.5] * 3, [2] * 3, [to_base])
        for p in result[0]: np.testing.assert_allclose(p, expected, atol=1e-6)

    def test_source_manifest_rejects_path_traversal_before_download(self):
        from scripts.fetch_finger_fret import fetch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); manifest = root / 'source.json'
            manifest.write_text(json.dumps({'source': 'https://github.com/LincLabUCCS/Albert', 'revision': '0' * 40,
                'files': [{'path': '../outside.jpg', 'size': 1, 'sha256': '0' * 64, 'git_blob': '0' * 40}]}))
            with self.assertRaises(ValueError): fetch(manifest, root / 'raw')
            self.assertFalse((root / 'raw').exists())


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Optional training environment')
class HeatmapTests(unittest.TestCase):
    def test_invalid_targets_do_not_create_peaks_or_change_loss(self):
        import torch
        from finger_fret_pose import MAX_POINTS, heatmaps, masked_loss, network
        torch.set_num_threads(2)
        points = torch.zeros(1, 3, MAX_POINTS, 2); points[0, 0, 0] = torch.tensor([20, 30])
        valid = torch.zeros(1, 3, MAX_POINTS, dtype=torch.bool); valid[0, 0, 0] = True
        target, mask = heatmaps(points, valid)
        self.assertEqual(float(target[0, 0, 30, 20]), 1)
        self.assertEqual(float(target[0, 1:].sum()), 0)
        logits = network()(torch.zeros(1, 3, SIZE, SIZE))
        a = masked_loss(logits, target, mask)
        b = masked_loss(logits, target + (1 - mask) * 99, mask)
        self.assertTrue(torch.isfinite(a)); torch.testing.assert_close(a, b)
        a.backward()
        valid[:] = False; valid[0, 1, -1] = True; points[0, 1, -1] = torch.tensor([10, 20])
        target, _ = heatmaps(points, valid, size=256, sigma=2)
        self.assertEqual(float(target[0, 1, 20, 10]), 1)
        valid[:] = False
        target, mask = heatmaps(points, valid, size=256, sigma=2)
        self.assertEqual(float(target.sum() + mask.sum()), 0)


if __name__ == '__main__':
    unittest.main()
