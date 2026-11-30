"""Official 2D MedVKAN under the shared binary-segmentation protocol."""

from . import model as upstream
from .initialization import InitWeights_He


class MedVKAN(upstream.MedVKAN):
    def __init__(self, in_channels=3, out_channels=1):
        if in_channels < 1 or out_channels < 1:
            raise ValueError("MedVKAN requires positive input/output channels.")
        if upstream.selective_scan_fn is None:
            raise ImportError(
                "MedVKAN requires mamba_ssm.ops.selective_scan_interface.selective_scan_fn "
                "and its compiled CUDA extension. Install compatible PyTorch/CUDA/Mamba "
                "dependencies, then run scripts/check_runtime.py --configs glas "
                "--models medvkan --batch-size 4 --device cuda:0. No replacement backend is used."
            ) from upstream._SCAN_IMPORT_ERROR
        from dynamic_network_architectures.initialization.weight_init import init_last_bn_before_add_to_0

        features = [24, 48, 96, 192, 384, 768]
        options = dict(feat_size=features, depths=[4, 4], drop_path_rate=0.3,
                       drop_rate=0.3, attn_drop_rate=0.3)
        super().__init__(
            encoder_args=dict(options, in_chans=192, num_input_channels=in_channels),
            decoder_args=dict(options, num_classes=out_channels, deep_supervision=False),
        )
        self.apply(InitWeights_He(1e-2))
        self.apply(init_last_bn_before_add_to_0)
        self.in_channels = in_channels
        self.comparison_config = {
            "method": "MedVKAN", "spatial_dims": 2, **options,
            "input_channels": in_channels, "output_channels": out_channels,
            "deep_supervision": False, "pretrained": False,
            "scan_backend": "mamba_ssm.ops.selective_scan_interface.selective_scan_fn",
            "training_protocol": "shared_project_binary_segmentation",
        }

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError("MedVKAN expects an NCHW tensor with the configured input channels.")
        if any(size < 32 or size % 32 for size in x.shape[-2:]):
            raise ValueError("MedVKAN height/width must be multiples of 32 and at least 32.")
        if not x.is_cuda:
            raise ValueError("MedVKAN's selective_scan_fn requires CUDA input.")
        return super().forward(x)


__all__ = ["MedVKAN"]
