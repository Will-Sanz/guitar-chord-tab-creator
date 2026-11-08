"""Pretrained spatial encoder / U-Net decoder; outputs markers, never chord logits."""
ARCHITECTURE = 'mobilenet_v2_unet_named11_availability10_128_v1'


def network(weights=None):
    import torch
    from torch import nn
    from torchvision.models import mobilenet_v2
    from supervised_train import pretrained

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.GroupNorm(4, b), nn.ReLU(),
                             nn.Conv2d(b, b, 3, padding=1, bias=False), nn.GroupNorm(4, b), nn.ReLU())

    class MobileUNet(nn.Module):
        def __init__(self):
            super().__init__()
            base = pretrained(weights) if weights else mobilenet_v2(weights=None)
            self.encoder = base.features[:18]
            self.d3, self.d2, self.d1, self.d0 = block(416, 96), block(128, 48), block(72, 32), block(48, 16)
            self.rgb = block(3, 8); self.fuse = block(24, 16)
            self.markers = nn.Conv2d(16, 11, 3, padding=1, bias=False)
            self.availability = nn.Linear(16, 10)
            self.register_buffer('mean', torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
            self.register_buffer('std', torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))

        def forward(self, x):
            f = torch.nn.functional; skips = []
            a = (x - self.mean) / self.std
            for i, layer in enumerate(self.encoder):
                a = layer(a)
                if i in (1, 3, 6, 13, 17): skips.append(a)
            a, b, c, d, e = skips
            z = self.d3(torch.cat((f.interpolate(e, size=d.shape[-2:], mode='bilinear', align_corners=False), d), 1))
            z = self.d2(torch.cat((f.interpolate(z, size=c.shape[-2:], mode='bilinear', align_corners=False), c), 1))
            z = self.d1(torch.cat((f.interpolate(z, size=b.shape[-2:], mode='bilinear', align_corners=False), b), 1))
            z = self.d0(torch.cat((f.interpolate(z, size=a.shape[-2:], mode='bilinear', align_corners=False), a), 1))
            z = self.fuse(torch.cat((f.interpolate(z, size=x.shape[-2:], mode='bilinear', align_corners=False), self.rgb(x)), 1))
            return self.markers(z), self.availability(z.mean((2, 3)))
    return MobileUNet()
