"""Export one or more accuracy_train.py checkpoints to a website-compatible ONNX.

Usage: python scripts/acc_export_onnx.py OUT.onnx CKPT [CKPT ...]
The browser expects input "input" (N,3,224,224, ImageNet-normalized RGB) and ten
logits ordered G C D A E Em Am Dm F unknown. Several checkpoints are averaged
in probability space; the result is returned as log-probabilities with a fixed
very low "unknown" logit, so the browser softmax reproduces the averaged
probabilities and its existing .4 cutoff still yields "unknown".
"""
import sys
import numpy as np
import onnxruntime as ort
from accuracy_train import make_model
import torch


class Ensemble(torch.nn.Module):
    def __init__(self, paths):
        super().__init__()
        self.members = torch.nn.ModuleList()
        for p in paths:
            ck = torch.load(p, map_location='cpu', weights_only=False)
            m = make_model(ck['arch'], pretrained=False)
            m.load_state_dict(ck['state_dict']); m.eval()
            self.members.append(m)

    def forward(self, x):
        p = torch.stack([m(x).softmax(1) for m in self.members]).mean(0)
        logp = p.clamp_min(1e-12).log()
        return torch.cat([logp, torch.full_like(logp[:, :1], -60.)], 1)


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    model = Ensemble(paths).eval()
    x = torch.randn(2, 3, 224, 224)
    torch.onnx.export(model, x, out, input_names=['input'], output_names=['logits'],
                      dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=17)
    ref = model(x).detach().numpy()
    got = ort.InferenceSession(out, providers=['CPUExecutionProvider']).run(None, {'input': x.numpy()})[0]
    diff = float(np.abs(np.exp(ref[:, :9]) - np.exp(got[:, :9])).max())
    print(out, 'max probability difference', diff)
    assert diff < 1e-4


if __name__ == '__main__':
    main()
