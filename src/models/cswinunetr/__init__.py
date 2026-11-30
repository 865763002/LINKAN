"""Preserve the official two-class CSWinUNETR head and expose binary logits."""

from torch import nn


class CSWinUNETR(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        if out_channels != 1:
            raise ValueError('The CSWinUNETR comparison adapter expects one foreground output')
        try:
            from .network import CSWinUNETR as OriginalCSWinUNETR
        except ImportError as error:
            raise ImportError('CSWinUNETR requires MONAI; install requirements/comparisons_2026.txt') from error
        self.network = OriginalCSWinUNETR(in_channels=in_channels, out_channels=2, spatial_dims=2)
        self.comparison_config = {
            'method': 'CSWinUNETR', 'spatial_dims': 2, 'pretrained': False,
            'input_channels': in_channels, 'native_output_channels': 2,
            'output_channels': 1, 'binary_conversion': 'foreground_logit_minus_background_logit',
            'feature_size': 48, 'depths': [2, 2, 2, 2], 'heads': [2, 4, 8, 16],
            'sds_stages': [True, False, False, False], 'sds_kernel_sizes': [11, 9, 7, 5],
            'stripe_widths': [1, 2, 7, 7], 'pool_ratios': [8, 4, 2, 1],
            'training_protocol': 'shared_project_binary_segmentation',
        }

    def forward(self, x):
        logits = self.network(x)
        # sigmoid(fg-bg) == softmax([bg, fg])[:, 1], retaining both learned heads.
        return logits[:, 1:2] - logits[:, 0:1]


__all__ = ['CSWinUNETR']
