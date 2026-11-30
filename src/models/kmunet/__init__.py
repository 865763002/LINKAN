"""KMUNet integration; keep the upstream network and require its CUDA scan."""

from . import model as upstream


class KMUNet(upstream.KMUNet):
    def __init__(self, in_channels=3, out_channels=1):
        # The upstream KAN patch embedding is fixed to 16 * 3 channels.
        if in_channels != 3:
            raise ValueError("KMUNet's original KAN patch embedding requires RGB input (in_channels=3).")
        if out_channels < 1:
            raise ValueError("KMUNet requires positive out_channels.")
        if upstream.selective_scan_fn is None:
            raise ImportError(
                "KMUNet requires mamba_ssm.ops.selective_scan_interface.selective_scan_fn "
                "and its compiled CUDA extension. Install compatible PyTorch/CUDA/Mamba "
                "dependencies and run scripts/check_runtime.py --configs glas --models kmunet "
                "--device cuda:0. No replacement backend is used."
            ) from upstream._SCAN_IMPORT_ERROR
        super().__init__(input_channels=in_channels, num_classes=out_channels,
                         depths=[1, 2, 6, 2], hidden_dims=[64, 128, 256, 512],
                         patch_size=4, bridge=True)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.input_channels:
            raise ValueError("KMUNet expects an NCHW RGB tensor.")
        if any(size < 64 or size % 64 for size in x.shape[-2:]):
            raise ValueError("KMUNet input height and width must be positive multiples of 64.")
        if not x.is_cuda:
            raise ValueError("KMUNet's selective_scan_fn requires CUDA input.")
        return super().forward(x)


__all__ = ["KMUNet"]
