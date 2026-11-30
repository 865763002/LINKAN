"""The supplied ASyMnet architecture, with its original fixed 448 input grid."""

from torch import nn
from torch.nn import functional as F


class ASyMnet(nn.Module):
    comparison_input_size = 448

    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        from . import network

        if network.selective_scan_fn is None:
            raise ImportError('ASyMnet requires the real mamba_ssm selective_scan_fn CUDA extension. '
                              'Use a compatible Linux/PyTorch/CUDA/Mamba environment, then run '
                              'python -m src.models.asymnet train --config cvc --device cuda:0 --batch-size 2. '
                              'No reference or substitute scan is selected.')
        self.network = network.VSSM(in_chans=in_channels, num_classes=out_channels)
        self.comparison_config = {
            'method': 'ASyMnet', 'spatial_dims': 2, 'pretrained': False,
            'input_channels': in_channels, 'output_channels': out_channels,
            'model_input_hw': [448, 448], 'depths': [2, 2, 9, 2],
            'decoder_depths': [2, 9, 2, 2], 'channels': [96, 192, 384, 768],
            'scan_backend': 'mamba_ssm.ops.selective_scan_interface.selective_scan_fn',
            'diagnostic_scan_outputs': 'not_used_as_segmentation_logits',
            'training_protocol': 'shared_project_binary_segmentation',
        }

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError('ASyMnet expects NCHW images')
        if not x.is_cuda:
            raise ValueError('ASyMnet requires CUDA input for its original selective scan')
        size = x.shape[-2:]
        image = F.interpolate(x, (448, 448), mode='bilinear', align_corners=False)
        # The remaining eight outputs visualize scan features, not segmentation heads.
        logits = self.network(image)[0]
        return F.interpolate(logits, size, mode='bilinear', align_corners=False)


__all__ = ['ASyMnet']
