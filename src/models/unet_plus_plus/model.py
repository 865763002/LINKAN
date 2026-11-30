import torch
import torch.nn as nn

from ..common import ConvBlock, match_size, resize_to_input


class UNetPlusPlus(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=(64, 128, 256, 512, 1024)):
        super().__init__()
        f = features
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.x00 = ConvBlock(in_channels, f[0])
        self.x10 = ConvBlock(f[0], f[1])
        self.x20 = ConvBlock(f[1], f[2])
        self.x30 = ConvBlock(f[2], f[3])
        self.x40 = ConvBlock(f[3], f[4])
        self.x01 = ConvBlock(f[0] + f[1], f[0])
        self.x11 = ConvBlock(f[1] + f[2], f[1])
        self.x21 = ConvBlock(f[2] + f[3], f[2])
        self.x31 = ConvBlock(f[3] + f[4], f[3])
        self.x02 = ConvBlock(f[0] * 2 + f[1], f[0])
        self.x12 = ConvBlock(f[1] * 2 + f[2], f[1])
        self.x22 = ConvBlock(f[2] * 2 + f[3], f[2])
        self.x03 = ConvBlock(f[0] * 3 + f[1], f[0])
        self.x13 = ConvBlock(f[1] * 3 + f[2], f[1])
        self.x04 = ConvBlock(f[0] * 4 + f[1], f[0])
        self.head = nn.Conv2d(f[0], out_channels, 1)

    def _up_to(self, x, ref):
        return match_size(self.up(x), ref)

    def forward(self, x):
        x00 = self.x00(x)
        x10 = self.x10(self.pool(x00))
        x20 = self.x20(self.pool(x10))
        x30 = self.x30(self.pool(x20))
        x40 = self.x40(self.pool(x30))
        x01 = self.x01(torch.cat([x00, self._up_to(x10, x00)], 1))
        x11 = self.x11(torch.cat([x10, self._up_to(x20, x10)], 1))
        x21 = self.x21(torch.cat([x20, self._up_to(x30, x20)], 1))
        x31 = self.x31(torch.cat([x30, self._up_to(x40, x30)], 1))
        x02 = self.x02(torch.cat([x00, x01, self._up_to(x11, x00)], 1))
        x12 = self.x12(torch.cat([x10, x11, self._up_to(x21, x10)], 1))
        x22 = self.x22(torch.cat([x20, x21, self._up_to(x31, x20)], 1))
        x03 = self.x03(torch.cat([x00, x01, x02, self._up_to(x12, x00)], 1))
        x13 = self.x13(torch.cat([x10, x11, x12, self._up_to(x22, x10)], 1))
        x04 = self.x04(torch.cat([x00, x01, x02, x03, self._up_to(x13, x00)], 1))
        return resize_to_input(self.head(x04), x)
