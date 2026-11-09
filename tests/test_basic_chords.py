import tempfile
from pathlib import Path
import unittest
import numpy as np
import basic_chords as joints
import basic_chords_rgb as image_joints


class BasicChordsTests(unittest.TestCase):
    def test_all_eight_labels_fit_roundtrip_and_unavailable_hand(self):
        rows = [dict(chord=c, corpus='fixture', instructor_id='fixture', group=c) for c in joints.LABELS]
        x = np.random.default_rng(581).normal(size=(len(rows), 441)).astype(np.float32)
        state = joints.fit(x, rows, regularization=.01)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'head.npz'; np.savez_compressed(path, **state)
            restored = joints.load_model(path)
            self.assertEqual(joints.calls(joints.predict(x, restored)).tolist(), list(range(9)))
            self.assertEqual(int(joints.calls(joints.predict(x[:1], restored, np.array([False])))[0]), 8)
            state['labels'] = np.array(tuple(reversed(joints.LABELS)))
            np.savez_compressed(path, **state)
            with self.assertRaises(ValueError):
                joints.load_model(path)

    def test_image_context_model_supports_all_outputs_and_rejects_bad_dimensions(self):
        rows = [dict(chord=c, corpus='fixture', instructor_id='fixture', group=c) for c in joints.LABELS]
        x = np.random.default_rng(582).normal(size=(len(rows), image_joints.SIZE)).astype(np.float32)
        state = image_joints.fit(x, rows)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'head.npz'; np.savez_compressed(path, **state)
            restored = image_joints.load_model(path)
            self.assertEqual(joints.calls(image_joints.predict(x, restored)).tolist(), list(range(9)))
            with self.assertRaises(ValueError):
                image_joints.predict(x[:, :-1], restored)
            state['coef'][0, 0] = float('nan')
            np.savez_compressed(path, **state)
            with self.assertRaises(ValueError):
                image_joints.load_model(path)


if __name__ == '__main__':
    unittest.main()
