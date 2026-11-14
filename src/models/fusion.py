import torch
import torch.nn as nn
import torch.nn.functional as F


def make_norm2d(channels, norm_type):
    if norm_type == "batch":
        return nn.BatchNorm2d(channels)
    groups = min(8, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ConvNormActBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, norm_type="group", act=True, bias=False):
        super().__init__()
        padding = kernel_size // 2
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias),
            make_norm2d(out_channels, norm_type),
        ]
        if act:
            layers.append(nn.ReLU(inplace=False))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


def _gauss_kernel(channels, device, dtype):
    kernel = torch.tensor(
        [
            [1.0, 4.0, 6.0, 4.0, 1.0],
            [4.0, 16.0, 24.0, 16.0, 4.0],
            [6.0, 24.0, 36.0, 24.0, 6.0],
            [4.0, 16.0, 24.0, 16.0, 4.0],
            [1.0, 4.0, 6.0, 4.0, 1.0],
        ],
        device=device,
        dtype=dtype,
    )
    return kernel.div(256.0).repeat(channels, 1, 1, 1)


def _conv_gauss(image, kernel):
    return F.conv2d(F.pad(image, (2, 2, 2, 2), mode="reflect"), kernel, groups=image.shape[1])


def _upsample(x, channels):
    zeros_w = torch.zeros_like(x)
    merged = torch.cat([x, zeros_w], dim=3).view(x.shape[0], x.shape[1], x.shape[2] * 2, x.shape[3])
    merged = merged.permute(0, 1, 3, 2)
    zeros_h = torch.zeros(
        x.shape[0], x.shape[1], x.shape[3], x.shape[2] * 2, device=x.device, dtype=x.dtype
    )
    merged = torch.cat([merged, zeros_h], dim=3).view(
        x.shape[0], x.shape[1], x.shape[3] * 2, x.shape[2] * 2
    )
    return _conv_gauss(merged.permute(0, 1, 3, 2), 4 * _gauss_kernel(channels, x.device, x.dtype))


def make_laplace(image, channels):
    filtered = _conv_gauss(image, _gauss_kernel(channels, image.device, image.dtype))
    downsampled = filtered[:, :, ::2, ::2]
    upsampled = _upsample(downsampled, channels)
    if upsampled.shape[-2:] != image.shape[-2:]:
        upsampled = F.interpolate(upsampled, size=image.shape[-2:], mode="bilinear", align_corners=False)
    return image - upsampled


def make_skip_projection(skip_channels, out_channels, norm_type="group"):
    return ConvNormActBlock(skip_channels, out_channels, kernel_size=1, norm_type=norm_type)


__all__ = ["ConvNormActBlock", "make_laplace", "make_norm2d", "make_skip_projection"]

