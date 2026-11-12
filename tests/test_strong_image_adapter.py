import unittest
import torch
from strong_image_adapter import adapter,PARENT,network
from nine_chord_followup import LABELS


class AdapterTests(unittest.TestCase):
    def test_initial_heads_match_original_pairwise_odds(self):
        torch.set_num_threads(2)
        base=network();base.load_state_dict(torch.load(PARENT,map_location='cpu',weights_only=True)['state_dict'],strict=True);base.eval()
        model=adapter().eval();x=torch.zeros(1,3,224,224)
        with torch.inference_mode():
            logits=base(x);actual=model(x).sigmoid()
            expected=torch.stack([(logits[:,LABELS.index(a)]-logits[:,LABELS.index(b)]).sigmoid() for a,b in [('F','C'),('Dm','D')]],1)
        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
