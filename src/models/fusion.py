import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_norm2d(channels, norm_type):
    if norm_type == "batch":
        return nn.BatchNorm2d(channels)
    groups = min(8, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ConvNormActBlock(nn.Module):
    """Small Conv-Norm-Activation block used by LINKAN."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, norm_type="group", act=True, bias=False):
        super().__init__()
        padding = kernel_size // 2
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias),
            _make_norm2d(out_channels, norm_type),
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
    kernel /= 256.0
    return kernel.repeat(channels, 1, 1, 1)


def _downsample(x):
    return x[:, :, ::2, ::2]


def _conv_gauss(img, kernel):
    img = F.pad(img, (2, 2, 2, 2), mode="reflect")
    return F.conv2d(img, kernel, groups=img.shape[1])


def _upsample(x, channels):
    zeros_w = torch.zeros(x.shape[0], x.shape[1], x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)
    cc = torch.cat([x, zeros_w], dim=3)
    cc = cc.view(x.shape[0], x.shape[1], x.shape[2] * 2, x.shape[3])
    cc = cc.permute(0, 1, 3, 2)
    zeros_h = torch.zeros(x.shape[0], x.shape[1], x.shape[3], x.shape[2] * 2, device=x.device, dtype=x.dtype)
    cc = torch.cat([cc, zeros_h], dim=3)
    cc = cc.view(x.shape[0], x.shape[1], x.shape[3] * 2, x.shape[2] * 2)
    x_up = cc.permute(0, 1, 3, 2)
    return _conv_gauss(x_up, 4 * _gauss_kernel(channels, x.device, x.dtype))


def make_laplace(img, channels):
    filtered = _conv_gauss(img, _gauss_kernel(channels, img.device, img.dtype))
    down = _downsample(filtered)
    up = _upsample(down, channels)
    if up.shape[2] != img.shape[2] or up.shape[3] != img.shape[3]:
        up = F.interpolate(up, size=(img.shape[2], img.shape[3]), mode="bilinear", align_corners=False)
    return img - up


class FixedMultiScaleSobelPrior(nn.Module):
    """Parameter-free Sobel magnitude pyramid with the same interface as MGPG."""

    def __init__(self, input_channels=3, output_channels=48):
        super().__init__()
        self.input_channels = int(input_channels)
        self.output_channels = int(output_channels)
        if self.input_channels < 1 or self.output_channels < 1:
            raise ValueError("Sobel prior channel counts must be positive.")
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        )
        sobel_y = sobel_x.t().contiguous()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3), persistent=False)

    def forward(self, x):
        kernels_x = self.sobel_x.to(dtype=x.dtype).repeat(self.input_channels, 1, 1, 1)
        kernels_y = self.sobel_y.to(dtype=x.dtype).repeat(self.input_channels, 1, 1, 1)
        grad_x = F.conv2d(x, kernels_x, padding=1, groups=self.input_channels)
        grad_y = F.conv2d(x, kernels_y, padding=1, groups=self.input_channels)
        magnitude = torch.sqrt(grad_x.square() + grad_y.square() + 1e-6).mean(dim=1, keepdim=True)
        scale = magnitude.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        magnitude = magnitude / scale
        edge_feature = magnitude.repeat(1, self.output_channels, 1, 1)
        edge_logits = torch.logit(magnitude.clamp(1e-4, 1.0 - 1e-4))
        return {
            "g0": edge_feature,
            "g1": F.avg_pool2d(edge_feature, kernel_size=2, stride=2),
            "g2": F.avg_pool2d(edge_feature, kernel_size=4, stride=4),
            "g3": F.avg_pool2d(edge_feature, kernel_size=8, stride=8),
            "g4": F.avg_pool2d(edge_feature, kernel_size=16, stride=16),
            "edge_logits": edge_logits,
        }


def make_skip_projection(skip_channels, out_channels, norm_type="group"):
    """Learnable projection shared by LINKAN skip-fusion variants."""
    return ConvNormActBlock(skip_channels, out_channels, kernel_size=1, norm_type=norm_type)


class SkipProjectionOnly(nn.Module):
    """UBSF ablation path retaining exactly the same channel projection."""

    def __init__(self, skip_channels, out_channels, norm_type="group"):
        super().__init__()
        self.skip_proj = make_skip_projection(skip_channels, out_channels, norm_type)

    def forward(self, skip_feat):
        return self.skip_proj(skip_feat)


class AttentionGateFusion(nn.Module):
    """Attention U-Net gate used as a controlled replacement for UBSF."""

    def __init__(self, skip_channels, gate_channels, out_channels, norm_type="group"):
        super().__init__()
        self.skip_proj = make_skip_projection(skip_channels, out_channels, norm_type)
        self.skip_transform = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.gate_transform = nn.Conv2d(gate_channels, out_channels, kernel_size=1, bias=False)
        self.activation = nn.ReLU(inplace=False)
        self.attention = nn.Sequential(nn.Conv2d(out_channels, 1, kernel_size=1), nn.Sigmoid())

    def forward(self, skip_feat, gate_feat):
        skip_feat = self.skip_proj(skip_feat)
        gate_feat = F.interpolate(
            gate_feat, size=skip_feat.shape[-2:], mode="bilinear", align_corners=False
        )
        weights = self.attention(
            self.activation(self.skip_transform(skip_feat) + self.gate_transform(gate_feat))
        )
        return skip_feat * weights


__all__ = [
    "AttentionGateFusion",
    "ConvNormActBlock",
    "FixedMultiScaleSobelPrior",
    "SkipProjectionOnly",
    "make_skip_projection",
    "make_laplace",
]
