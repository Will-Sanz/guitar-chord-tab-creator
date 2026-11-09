import unittest
from collections import Counter
from eight_chord_teachers import windows
from upload_tabs import CHORDS


class TeachingProtocolTests(unittest.TestCase):
    def test_new_instructor_has_all_eight_and_never_enters_training(self):
        declared = windows()
        evaluation = [r for r in declared if r['split'] == 'new_pilot']
        self.assertEqual(Counter(r['chord'] for r in evaluation), dict.fromkeys(CHORDS, 2))
        self.assertEqual({r['corpus'] for r in evaluation}, {'good_guitarist'})
        self.assertNotIn('good_guitarist', {r['corpus'] for r in declared if r['split'] == 'train'})
        self.assertEqual({r['chord'] for r in declared if r['corpus'] == 'justin_sandercoe'}, set(CHORDS))
        for row in declared:
            self.assertEqual(row['duration'], 1)
            x0, y0, x1, y1 = row['roi']
            self.assertTrue(0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1)


if __name__ == '__main__':
    unittest.main()
