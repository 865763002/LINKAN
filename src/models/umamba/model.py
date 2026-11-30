import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings

_MAMBA_IMPORT_ERROR = None
try:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"mamba_ssm\..*")
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"transformers\..*")
        from mamba_ssm import Mamba
except ImportError as exc:  # pragma: no cover - optional dependency
    Mamba = None
    _MAMBA_IMPORT_ERROR = exc


class BasicResBlock(nn.Module):
    """2D simplification of GitHub/U-Mamba UMambaBot_2d.py BasicResBlock."""

    def __init__(self, input_channels, output_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, output_channels, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(output_channels, eps=1e-5, affine=True)
        self.act1 = nn.LeakyReLU(inplace=True)
        self.conv2 = nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(output_channels, eps=1e-5, affine=True)
        self.act2 = nn.LeakyReLU(inplace=True)
        self.conv3 = None
        if stride != 1 or input_channels != output_channels:
            self.conv3 = nn.Conv2d(input_channels, output_channels, kernel_size=1, stride=stride, bias=False)

    def forward(self, x):
        y = self.conv1(x)
        y = self.act1(self.norm1(y))
        y = self.norm2(self.conv2(y))
        if self.conv3 is not None:
            x = self.conv3(x)
        return self.act2(y + x)


class UpsampleLayer(nn.Module):
    def __init__(self, input_channels, output_channels, scale_factor=2, mode="nearest"):
        super().__init__()
        self.conv = nn.Conv2d(input_channels, output_channels, kernel_size=1)
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x, size=None):
        if size is None:
            x = F.interpolate(x, scale_factor=self.scale_factor, mode=self.mode)
        else:
            x = F.interpolate(x, size=size, mode=self.mode)
        return self.conv(x)


class MambaLayer(nn.Module):
    """U-Mamba bottleneck using the actual Mamba implementation."""

    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        if Mamba is None:
            raise ImportError(
                "U-Mamba requires a working mamba_ssm.Mamba import. "
                "An MLP replacement is not a valid comparison model. "
                "Install compatible Mamba/CUDA dependencies and rerun the runtime check."
            ) from _MAMBA_IMPORT_ERROR
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        try:
            self.mamba = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand, bimamba_type="v3")
        except TypeError:
            self.mamba = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_backend = f"{type(self.mamba).__module__}.{type(self.mamba).__qualname__}"

    def forward(self, x):
        dtype = x.dtype
        if x.dtype == torch.float16:
            x = x.float()
        B, C = x.shape[:2]
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        x_flat = x.reshape(B, C, n_tokens).transpose(-1, -2)
        x_norm = self.norm(x_flat)
        pad_tokens = (-n_tokens) % 5
        if pad_tokens:
            x_norm = F.pad(x_norm, (0, 0, 0, pad_tokens))
        out = self.mamba(x_norm)
        if pad_tokens:
            out = out[:, :n_tokens]
        out = out.transpose(-1, -2).reshape(B, C, *img_dims)
        return out.to(dtype=dtype)


class UMamba(nn.Module):
    """UMambaBot-style 2D network adapted from GitHub/U-Mamba/UMambaBot_2d.py."""

    def __init__(self, input_channels=3, out_channels=1, features=None, n_blocks_per_stage=None, n_blocks_per_decoder=None, **kwargs):
        super().__init__()
        features = features or [90, 180, 360, 720, 1024]
        n_blocks_per_stage = n_blocks_per_stage or [2, 2, 2, 2, 2]
        n_blocks_per_decoder = n_blocks_per_decoder or [1, 2, 2, 2]
        self.stem = self._make_stage(input_channels, features[0], n_blocks_per_stage[0], stride=1)
        self.enc1 = self._make_stage(features[0], features[1], n_blocks_per_stage[1], stride=2)
        self.enc2 = self._make_stage(features[1], features[2], n_blocks_per_stage[2], stride=2)
        self.enc3 = self._make_stage(features[2], features[3], n_blocks_per_stage[3], stride=2)
        self.enc4 = self._make_stage(features[3], features[4], n_blocks_per_stage[4], stride=2)
        self.mamba_layer = MambaLayer(features[4])
        self.up3 = UpsampleLayer(features[4], features[3])
        self.dec3 = self._make_stage(features[3] * 2, features[3], n_blocks_per_decoder[0], stride=1)
        self.up2 = UpsampleLayer(features[3], features[2])
        self.dec2 = self._make_stage(features[2] * 2, features[2], n_blocks_per_decoder[1], stride=1)
        self.up1 = UpsampleLayer(features[2], features[1])
        self.dec1 = self._make_stage(features[1] * 2, features[1], n_blocks_per_decoder[2], stride=1)
        self.up0 = UpsampleLayer(features[1], features[0])
        self.dec0 = self._make_stage(features[0], features[0], n_blocks_per_decoder[3], stride=1)
        self.seg = nn.Conv2d(features[0], out_channels, kernel_size=1)

    @staticmethod
    def _make_stage(input_channels, output_channels, n_blocks, stride):
        blocks = [BasicResBlock(input_channels, output_channels, stride=stride)]
        blocks.extend(BasicResBlock(output_channels, output_channels, stride=1) for _ in range(n_blocks - 1))
        return nn.Sequential(*blocks)

    def forward(self, x):
        input_size = x.shape[-2:]
        s0 = self.stem(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.mamba_layer(self.enc4(s3))
        y = self.up3(s4, size=s3.shape[-2:])
        y = self.dec3(torch.cat([y, s3], dim=1))
        y = self.up2(y, size=s2.shape[-2:])
        y = self.dec2(torch.cat([y, s2], dim=1))
        y = self.up1(y, size=s1.shape[-2:])
        y = self.dec1(torch.cat([y, s1], dim=1))
        y = self.up0(y, size=s0.shape[-2:])
        y = self.dec0(y)
        y = self.seg(y)
        if y.shape[-2:] != input_size:
            y = F.interpolate(y, size=input_size, mode="bilinear", align_corners=False)
        return y
