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
    def test_named_subpixel_peak_and_partial_string_fit(self):
        from finger_fret_named import recover_strings, single_peak
        yy, xx = np.mgrid[:128, :128]
        probability = np.exp(-((xx - 30.25) ** 2 + (yy - 40.4) ** 2) / (2 * 1.5 ** 2)).astype(np.float32)
        np.testing.assert_allclose(single_peak(probability)[:2], [30.25, 40.4], atol=1e-4)
        measured = np.c_[np.full(6, 110), [10, 20, 31, 41, 51, 61]].astype(float)
        valid = np.array([1, 0, 1, 0, 0, 1], bool)
        reconstructed = recover_strings(measured, valid)
        np.testing.assert_array_equal(reconstructed[valid], measured[valid])
        np.testing.assert_allclose(reconstructed, measured, atol=1)
        self.assertIsNone(recover_strings(measured, np.array([1, 0, 0, 0, 0, 0], bool)))
        self.assertIsNone(recover_strings(np.zeros((6, 2)), np.ones(6, bool)))

    def test_named_features_preserve_digit_identity_without_inventing_missing_finger(self):
        from finger_fret_named import features
        fingers = np.array([[90, 52], [70, 36], [50, 28], [0, 0]])
        present = np.array([1, 1, 1, 0], bool)
        strings = np.c_[np.full(6, 110), np.arange(6) * 8 + 20]
        frets = np.array([[90, 20], [70, 20], [50, 20]])
        x, ok = features(fingers, present, frets, strings, np.ones(6, bool))
        y, other_ok = features(fingers[[1, 0, 2, 3]], present, frets, strings, np.ones(6, bool))
        self.assertTrue(ok and other_ok); self.assertEqual(x.shape, (30,)); self.assertFalse(np.allclose(x, y))
        np.testing.assert_array_equal(x[9:12], [0, 0, 0])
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
    def test_named_checkpoint_reload_preserves_mobile_and_spatial_outputs(self):
        import torch
        from finger_fret_mobile import network as mobile_network, ARCHITECTURE as mobile_arch
        from finger_fret_named import named_network, ARCHITECTURE, CHANNELS, NamedPredictor, infer
        torch.set_num_threads(2)
        image = np.zeros((1, 128, 128, 3), np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            for factory, architecture, spatial in [(mobile_network, mobile_arch, False), (named_network, ARCHITECTURE, True)]:
                model = factory(); model.spatial_objective = spatial
                before = infer(model, image)
                metadata = {'architecture': architecture, 'channels': list(CHANNELS), 'size': 128,
                            'thresholds': [.3, .3, .3], 'fret_distance': 1, 'spatial_objective': spatial}
                path = Path(directory) / 'model.pt'
                torch.save({'metadata': metadata, 'state_dict': model.state_dict()}, path)
                loaded = NamedPredictor(path); after = infer(loaded.model, image)
                for a, b in zip(before, after): np.testing.assert_array_equal(a, b)
                self.assertTrue(all(np.isfinite(a).all() for a in after))


    def test_spatial_loss_ignores_absent_markers_and_rewards_correct_location(self):
        import torch
        from finger_fret_named import spatial_loss, marker_maps
        target = torch.zeros(1, 11, 128, 128); mask = torch.zeros_like(target)
        target[0, 0, 30, 20] = 1; mask[:, 0] = 1
        logits = torch.zeros_like(target, requires_grad=True)
        loss = spatial_loss(logits, target, mask)
        better = logits.detach().clone(); better[0, 0, 30, 20] = 10
        self.assertLess(float(spatial_loss(better, target, mask).detach()), float(loss.detach()))
        absent = target.clone(); absent[:, 1:] = 99
        torch.testing.assert_close(spatial_loss(logits, absent, mask), loss)
        loss.backward(); self.assertEqual(float(logits.grad[:, 1:].abs().sum()), 0)
        model = type('Model', (), {'spatial_objective': True})()
        maps = marker_maps(model, better)
        self.assertEqual(int(maps[0, 0].argmax()), 30 * 128 + 20)
        self.assertTrue(torch.isfinite(maps).all()); self.assertLessEqual(float(maps.max()), 1.)

    def test_assignment_tip_filters_transfer_to_named_heads_without_changing_source(self):
        import torch
        from finger_fret_pose import network
        from finger_fret_named import named_network
        from supervised_model import sha256
        old = network(); old.output[0] = torch.nn.Conv2d(16, 21, 3, padding=1, bias=False)
        with torch.no_grad():
            for i in range(21): old.output[0].weight[i].fill_(i / 21)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'assignment.pt'; torch.save(old.state_dict(), path); before = sha256(path)
            new = named_network(assignment=path)
            np.testing.assert_allclose(new.markers.weight[:4, 0, 0, 0].detach().numpy(), np.array([8, 12, 16, 20]) / 21)
            self.assertEqual(sha256(path), before)

    def test_ordered_head_balances_originals_across_unequal_duplicate_views(self):
        from finger_fret_chords import fit, load, predict
        labels = ['C', 'G', 'D', 'F']; rows = []; xs = []; weights = []
        for j, count in enumerate([1, 2, 3, 4]):
            x = np.zeros(30, np.float32); x[j] = 1
            for _ in range(count): xs.append(x); rows.append({'chord': labels[j]}); weights.append(1 / count)
        validation = np.zeros((4, 30), np.float32); validation[:, :4] = np.eye(4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'head.npz'
            state, meta = fit(np.stack(xs), np.ones(len(xs), bool), rows, validation, np.ones(4, bool),
                [{'chord': label} for label in labels], path, architecture='ordered_finger_board30_softmax4_v1',
                sample_weights=np.array(weights), minimum_recall={'G': 1., 'D': 1.})
            self.assertTrue(meta['guard_passed']); np.testing.assert_allclose(state['mean'][:4], .25, atol=1e-6)
            loaded, _ = load(path); pred, _ = predict(validation, np.ones(4, bool), loaded)
            self.assertEqual(pred.tolist(), [0, 1, 2, 3])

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
