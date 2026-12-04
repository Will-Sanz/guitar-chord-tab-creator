from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from nine_chord_followup import LABELS
from strong_image_adapter import PARENT, adapter, network


class AdapterTests(unittest.TestCase):
    def test_initial_heads_match_original_pairwise_odds(self):
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]), TemporaryDirectory() as temporary:
            torch.manual_seed(581)
            base = network().eval()
            checkpoint = PARENT
            if checkpoint.is_file():
                base.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"])
            else:
                # The historical checkpoint is kept in the private experiment workspace.
                # The pairwise-odds identity must hold for any original classifier weights.
                checkpoint = Path(temporary) / "fixture.pt"
                torch.save({"state_dict": base.state_dict()}, checkpoint)
            with patch("strong_image_adapter.PARENT", checkpoint):
                fitted = adapter().eval()
            x = torch.linspace(-1, 1, 3 * 224 * 224).reshape(1, 3, 224, 224)
            with torch.inference_mode():
                logits = base(x)
                expected = torch.stack([(logits[:, LABELS.index(a)] - logits[:, LABELS.index(b)]).sigmoid()
                                        for a, b in [("F", "C"), ("Dm", "D")]], dim=1)
                torch.testing.assert_close(fitted(x).sigmoid(), expected, atol=1e-5, rtol=1e-5)
