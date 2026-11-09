import tempfile
from pathlib import Path
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'optional neural-model runtime')
class EightChordNeuralTests(unittest.TestCase):
    def test_safe_checkpoint_label_order_and_probability_cutoff(self):
        import numpy as np
        import eight_chord_neural as neural
        from basic_chords import LABELS
        from supervised_model import PREPROCESS
        torch.set_num_threads(2)
        model = neural.network()
        meta = {'architecture': neural.ARCHITECTURE, 'labels': list(LABELS), 'preprocessing': PREPROCESS, 'stage': 'finetuned'}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'head.pt'
            torch.save({'metadata': meta, 'state_dict': model.state_dict()}, path)
            restored, _ = neural.load_checkpoint(path)
            self.assertEqual(restored.classifier.out_features, 9)
            self.assertEqual(neural.labels_from(np.full((1, 9), 1 / 9)).tolist(), [8])
            self.assertEqual(neural.labels_from(np.eye(9)).tolist(), list(range(9)))
            meta['labels'] = list(reversed(LABELS))
            torch.save({'metadata': meta, 'state_dict': model.state_dict()}, path)
            with self.assertRaises(ValueError):
                neural.load_checkpoint(path)


if __name__ == '__main__':
    unittest.main()
