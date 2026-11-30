"""PMRNet under the shared two-dimensional binary segmentation protocol."""

from .network import PMRNet as OriginalPMRNet


class PMRNet(OriginalPMRNet):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__(in_channels=in_channels, num_classes=out_channels)
        self.comparison_config = {
            'method': 'PMRNet', 'spatial_dims': 2, 'pretrained': False,
            'channels': [24, 48, 96, 192], 'input_channels': in_channels,
            'output_channels': out_channels, 'training_protocol': 'shared_project_binary_segmentation',
        }


__all__ = ['PMRNet']
