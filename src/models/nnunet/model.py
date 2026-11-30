import torch.nn as nn

from ..common import ResidualBlock, UpBlock, resize_to_input


class NNUNet(nn.Module):
    """A compact 2D nnU-Net style residual encoder-decoder for this training loop."""

    def __init__(self, in_channels=3, out_channels=1, features=(32, 64, 128, 256, 320)):
        super().__init__()
        self.enc0 = ResidualBlock(in_channels, features[0], norm="instance")
        self.enc1 = ResidualBlock(features[0], features[1], stride=2, norm="instance")
        self.enc2 = ResidualBlock(features[1], features[2], stride=2, norm="instance")
        self.enc3 = ResidualBlock(features[2], features[3], stride=2, norm="instance")
        self.enc4 = ResidualBlock(features[3], features[4], stride=2, norm="instance")
        self.dec3 = UpBlock(features[4], features[3], features[3], norm="instance", residual=True)
        self.dec2 = UpBlock(features[3], features[2], features[2], norm="instance", residual=True)
        self.dec1 = UpBlock(features[2], features[1], features[1], norm="instance", residual=True)
        self.dec0 = UpBlock(features[1], features[0], features[0], norm="instance", residual=True)
        self.head = nn.Conv2d(features[0], out_channels, 1)

    def forward(self, x):
        x0 = self.enc0(x)
        x1 = self.enc1(x0)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)
        y = self.dec3(x4, x3)
        y = self.dec2(y, x2)
        y = self.dec1(y, x1)
        y = self.dec0(y, x0)
        return resize_to_input(self.head(y), x)
