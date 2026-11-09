from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import cv2
import numpy as np
import eight_chord_data as data


def labels_file(path, pairs):
    rows = ''.join(f'<row r="{i}"><c r="A{i}"><v>{frame}</v></c><c r="B{i}" t="inlineStr"><is><t>{chord}</t></is></c></row>' for i, (frame, chord) in enumerate(pairs, 1))
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('xl/worksheets/sheet1.xml', f'<worksheet xmlns="{data.NS["m"]}"><sheetData>{rows}</sheetData></worksheet>')


class EightChordDataTests(unittest.TestCase):
    def test_boundary_labels_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'labels.xlsx'
            labels_file(path, [(0, 'C'), (20, 'Dm')])
            self.assertEqual(data.frame_labels(path), [(0, 'C'), (20, 'Dm')])
            for pairs in ([(1, 'C')], [(0, 'C'), (0, 'D')], [(0, 'C'), (2.5, 'D')]):
                labels_file(path, pairs)
                with self.assertRaises(ValueError):
                    data.frame_labels(path)

    def test_actual_decoding_boundaries_groups_and_unseen_performer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root / 'videos').mkdir()
            for number in (1, 15):
                path = root / f'videos/video{number}.mov'
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 64))
                self.assertTrue(writer.isOpened())
                for _ in range(32):
                    writer.write(np.full((64, 64, 3), 100, np.uint8))
                writer.release()
                labels_file(root / f'videos/video{number}_labels.xlsx', [(0, 'G'), (16, 'Am')])
            with patch.object(data, 'SOURCE', root):
                train = list(data.source_video_rows(1)); held = list(data.source_video_rows(15))
            self.assertEqual([r['frame'] for r, _ in train], [6, 7, 8, 9, 22, 23, 24, 25])
            self.assertEqual({r['chord'] for r, _ in train}, {'G', 'Am'})
            self.assertEqual({r['split'] for r, _ in train}, {'train'})
            self.assertEqual({r['split'] for r, _ in held}, {'development'})
            self.assertFalse({r['instructor_id'] for r, _ in train} & {r['instructor_id'] for r, _ in held})
            self.assertEqual(train[0][1].shape, (224, 224, 3))


if __name__ == '__main__':
    unittest.main()
