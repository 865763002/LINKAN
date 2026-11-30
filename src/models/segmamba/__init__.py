"""SegMamba 2D comparison adapter; requires real selective-scan CUDA kernels."""

from .model import SegMamba2D
from .tosm import require_scan_backend


class SegMamba(SegMamba2D):
    def __init__(self, in_channels=3, out_channels=1):
        backend = require_scan_backend()
        if in_channels < 1 or out_channels < 1:
            raise ValueError("SegMamba requires positive input/output channels.")
        super().__init__(in_chans=in_channels, out_chans=out_channels,
                         depths=[2, 2, 2, 2], feat_size=[48, 96, 192, 384],
                         hidden_size=768, spatial_dims=2)
        self.comparison_config = {
            "method": "SegMamba", "adaptation": "2D", "spatial_dims": 2,
            "depths": [2, 2, 2, 2], "feat_size": [48, 96, 192, 384], "hidden_size": 768,
            "scan_routes": ["row_major", "reverse_row_major", "column_major"],
            "spatial_nslices": "feature_height",
            "mamba_backend": f"{backend.__module__}.{backend.__qualname__}",
            "implementation": "unfused_projections_and_causal_conv_with_cuda_selective_scan",
            "pretrained": False,
        }

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.in_chans:
            raise ValueError("SegMamba 2D expects an NCHW tensor with the configured channels.")
        if any(size < 32 or size % 16 for size in x.shape[-2:]):
            raise ValueError("SegMamba 2D height/width must be multiples of 16 and at least 32.")
        if not x.is_cuda:
            raise ValueError("SegMamba's production selective_scan_fn requires CUDA input.")
        return super().forward(x)


__all__ = ["SegMamba", "SegMamba2D"]
