import torch
import torch.nn as nn
import torch.nn.functional as F


def _match_size(x, ref):
    if x.shape[-2:] == ref.shape[-2:]:
        return x
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


class RepBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.identity = nn.BatchNorm2d(in_channels) if stride == 1 and in_channels == out_channels else None
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv3(x) + self.conv1(x)
        if self.identity is not None:
            out = out + self.identity(x)
        return self.act(out)


class MixerBlock(nn.Module):
    def __init__(self, channels, expansion=2):
        super().__init__()
        hidden = channels * expansion
        self.norm = nn.BatchNorm2d(channels)
        self.channel_mixer = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.spatial_mixer = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

    def forward(self, x):
        y = self.norm(x)
        y = self.spatial_mixer(y)
        y = self.channel_mixer(y)
        return x + y


class EncoderStage(nn.Module):
    def __init__(self, in_channels, out_channels, blocks, stride):
        super().__init__()
        layers = [RepBlock(in_channels, out_channels, stride=stride)]
        for _ in range(blocks - 1):
            layers.append(RepBlock(out_channels, out_channels))
        layers.append(MixerBlock(out_channels))
        self.stage = nn.Sequential(*layers)

    def forward(self, x):
        return self.stage(x)


class DecoderStage(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.fuse = nn.Sequential(
            RepBlock(out_channels + skip_channels, out_channels),
            MixerBlock(out_channels),
        )

    def forward(self, x, skip):
        x = self.up(x)
        x = _match_size(x, skip)
        return self.fuse(torch.cat([skip, x], dim=1))


class RepSegNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=2, channels=(32, 64, 128, 256, 512), blocks=(2, 2, 2, 2, 2)):
        super().__init__()
        c1, c2, c3, c4, c5 = channels
        b1, b2, b3, b4, b5 = blocks

        self.enc1 = EncoderStage(in_channels, c1, b1, stride=1)
        self.enc2 = EncoderStage(c1, c2, b2, stride=2)
        self.enc3 = EncoderStage(c2, c3, b3, stride=2)
        self.enc4 = EncoderStage(c3, c4, b4, stride=2)
        self.bottleneck = EncoderStage(c4, c5, b5, stride=2)

        self.dec4 = DecoderStage(c5, c4, c4)
        self.dec3 = DecoderStage(c4, c3, c3)
        self.dec2 = DecoderStage(c3, c2, c2)
        self.dec1 = DecoderStage(c2, c1, c1)
        self.head = nn.Conv2d(c1, num_classes, 1)

    def forward(self, x):
        input_size = x.shape[-2:]
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        x = self.bottleneck(e4)
        x = self.dec4(x, e4)
        x = self.dec3(x, e3)
        x = self.dec2(x, e2)
        x = self.dec1(x, e1)
        x = self.head(x)
        if x.shape[-2:] != input_size:
            x = F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)
        return x


class Rep_UNET_down(RepSegNet):
    def __init__(self, num_classes=2, in_channels=3, base_channels=32):
        channels = tuple(base_channels * scale for scale in (1, 2, 4, 8, 16))
        super().__init__(in_channels=in_channels, num_classes=num_classes, channels=channels)
