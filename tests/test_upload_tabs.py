import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest

import cv2
import numpy as np
from upload_tabs import CHORDS, FINGERINGS, analyze_video, segment_samples, tab_text, validate_segments
from web_app import make_server


class FakePredictor:
    labels = CHORDS
    metadata = {'name': 'I/O fixture; not an accuracy result', 'labels': list(CHORDS)}

    def predict_bgr(self, crop):
        return 'C', .8


def video_fixture(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 64))
    if not writer.isOpened():
        raise RuntimeError('Test video encoder unavailable')
    frame = np.zeros((64, 64, 3), np.uint8)
    frame[:, 32:] = 255
    for _ in range(10):
        writer.write(frame)
    writer.release()


class UploadTabsTests(unittest.TestCase):
    def test_confirm_backdate_clear_and_complete_coverage(self):
        samples = [dict(seconds=i / 5, chord=c) for i, c in enumerate(['C', 'C', 'G', 'C', 'unknown', 'D', 'D'])]
        segments = segment_samples(samples, 1.4)
        self.assertEqual(segments, [dict(start=0., end=.8, chord='C'), dict(start=.8, end=1., chord='unknown'), dict(start=1., end=1.4, chord='D')])
        validate_segments(segments, 1.4)
        with self.assertRaises(ValueError):
            segment_samples(samples[::-1], 1.4)

    def test_playable_eight_chord_export_and_invalid_timeline(self):
        segments = [dict(start=i, end=i + 1, chord=c) for i, c in enumerate(CHORDS)]
        text = tab_text(segments, 8, 'Example\nvideo')
        self.assertTrue(text.startswith('Example video\n'))
        self.assertIn('Dm', text)
        self.assertEqual(FINGERINGS['Dm'], 'xx0231')
        self.assertIn('----1-----', text)
        for value in (float('nan'), -1, 9):
            bad = [dict(start=0, end=value, chord='C')]
            with self.assertRaises(ValueError):
                tab_text(bad, 8)
        with self.assertRaises(ValueError):
            tab_text([dict(start=0, end=8, chord='H')], 8)

    def test_video_to_timeline_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'clip.avi'
            video_fixture(path)
            result = analyze_video(path, (0, 0, 1, 1), FakePredictor())
            self.assertEqual(result['frames_decoded'], 10)
            self.assertEqual(len(result['samples']), 5)
            self.assertEqual(result['segments'][0]['chord'], 'C')
            self.assertAlmostEqual(result['duration'], 1.)
            self.assertIn('C', tab_text(result['segments'], result['duration']))
            path.write_bytes(b'not a video')
            with self.assertRaises(ValueError):
                analyze_video(path, (0, 0, 1, 1), FakePredictor())

    def test_http_upload_poll_correction_export_and_origin_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_fixture(root / 'clip.avi')
            server = make_server(0, root / 'jobs')
            server.app.predictor = FakePredictor()
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=10)
            try:
                connection.request('GET', '/upload.html')
                response = connection.getresponse()
                self.assertEqual(response.status, 200); self.assertIn(b'Your video', response.read())
                connection.request('POST', '/api/jobs?roi=0,0,1,1', body=(root / 'clip.avi').read_bytes(), headers={'X-Tab-Request': '1'})
                response = connection.getresponse(); self.assertEqual(response.status, 202)
                identity = json.loads(response.read())['id']
                server.app.pool.submit(lambda: None).result(timeout=10)
                connection.request('GET', '/api/jobs/' + identity)
                response = connection.getresponse(); job = json.loads(response.read())
                self.assertEqual(job['status'], 'complete')
                self.assertFalse((root / 'jobs' / identity / 'upload.video').exists())
                segments = job['result']['segments']; segments[0]['chord'] = 'Dm'
                connection.request('POST', f'/api/jobs/{identity}/export', body=json.dumps({'segments': segments}), headers={'X-Tab-Request': '1'})
                response = connection.getresponse(); self.assertEqual(response.status, 200); self.assertIn(b'Dm', response.read())
                connection.request('GET', '/api/config', headers={'Origin': 'https://other.example'})
                response = connection.getresponse(); self.assertEqual(response.status, 403); response.read()
            finally:
                connection.close(); server.shutdown(); server.server_close(); server.app.pool.shutdown(); thread.join()


if __name__ == '__main__':
    unittest.main()
