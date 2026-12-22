from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_relu(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DecBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(conv_bn_relu(cin + cskip, cout), conv_bn_relu(cout, cout))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class UNetResNet34(nn.Module):

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet34_Weights, resnet34

        m = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu)   # /2, 64
        self.pool = m.maxpool                                # /4
        self.l1, self.l2, self.l3, self.l4 = m.layer1, m.layer2, m.layer3, m.layer4
        self.dec4 = DecBlock(512, 256, 256)   # /16
        self.dec3 = DecBlock(256, 128, 128)   # /8
        self.dec2 = DecBlock(128, 64, 64)     # /4
        self.dec1 = DecBlock(64, 64, 32)      # /2
        self.head = nn.Sequential(conv_bn_relu(32, 16), nn.Conv2d(16, 1, 1))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        size = x.shape[-2:]
        x = (x - self.mean) / self.std
        x0 = self.stem(x)
        e1 = self.l1(self.pool(x0))
        e2 = self.l2(e1)
        e3 = self.l3(e2)
        e4 = self.l4(e3)
        d = self.dec4(e4, e3)
        d = self.dec3(d, e2)
        d = self.dec2(d, e1)
        d = self.dec1(d, x0)
        d = F.interpolate(d, size=size, mode="bilinear", align_corners=False)
        return self.head(d)


class ConvAutoencoder(nn.Module):

    def __init__(self, bottleneck_ch: int = 64):
        super().__init__()
        chs = [3, 32, 64, 128, 128, 128]
        enc = []
        for a, b in zip(chs[:-1], chs[1:]):       # 5 раз stride 2: 256 -> 8
            enc += [nn.Conv2d(a, b, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
        enc.append(nn.Conv2d(128, bottleneck_ch, 1))
        self.encoder = nn.Sequential(*enc)

        dchs = [128, 128, 128, 64, 32, 32]
        dec = [nn.Conv2d(bottleneck_ch, 128, 1), nn.ReLU(inplace=True)]
        for a, b in zip(dchs[:-1], dchs[1:]):
            dec += [nn.ConvTranspose2d(a, b, 4, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
        dec += [nn.Conv2d(32, 3, 3, padding=1), nn.Sigmoid()]
        self.decoder = nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def build_model(kind: str, pretrained: bool = True):
    if kind == "sup":
        return UNetResNet34(pretrained=pretrained)
    if kind == "ae":
        return ConvAutoencoder()
    raise ValueError(kind)
