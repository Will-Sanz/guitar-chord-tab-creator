import copy
import unittest
from supervised_prepare import validate_holds


class HoldProtocolTests(unittest.TestCase):
    def setUp(self):
        self.row={'hold_id':'a','source_id':'source','setup_id':'setup','chord':'C','split':'train',
                  'start':1.,'end':2.,'label_evidence':'teaching label','release_evidence_seconds':.5,
                  'hand_roi':[.3,.3,.8,.8],'context_roi':[0,0,.2,.2]}

    def test_setup_crop_is_class_independent(self):
        other={**self.row,'hold_id':'b','chord':'G','start':3.,'end':4.}
        validate_holds({'holds':[self.row,other]})
        other['hand_roi']=[.4,.3,.8,.8]
        with self.assertRaises(ValueError):validate_holds({'holds':[self.row,other]})

    def test_reject_overlap_duplicate_and_missing_evidence(self):
        variants=[{**self.row,'hold_id':'b','start':1.5},self.row,
                  {**self.row,'hold_id':'b','label_evidence':''}]
        for other in variants:
            with self.assertRaises(ValueError):validate_holds({'holds':[self.row,other]})
        other=copy.deepcopy(self.row);other['context_roi']=other['hand_roi']
        with self.assertRaises(ValueError):validate_holds({'holds':[other]})


if __name__=='__main__':unittest.main()
