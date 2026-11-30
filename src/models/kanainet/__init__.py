"""The full KAN-AINet training configuration from the supplied source."""

import hashlib
from pathlib import Path

import torch
from torch import nn

from src import PROJECT_ROOT as ROOT
WEIGHT_NAME = 'convnext_tiny-983f1562.pth'
WEIGHT_SHA256 = '983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d'


def load_pretrained_encoder(network, path):
    if not path.is_file():
        raise FileNotFoundError('KAN-AINet requires the official ImageNet ConvNeXt-Tiny weights. '
                                'Run: python scripts/prepare_kanainet.py')
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            hasher.update(block)
    digest = hasher.hexdigest()
    if digest != WEIGHT_SHA256:
        raise ValueError('Official ConvNeXt-Tiny checkpoint hash mismatch; run scripts/prepare_kanainet.py')
    state = torch.load(path, map_location='cpu', weights_only=True)
    consumed = set()
    for target, indices in [('init_conv', (0, 1)), ('encoder1', (2, 3)), ('encoder2', (4, 5)),
                            ('encoder3', (6,)), ('encoder4', (7,))]:
        mapped = {}
        for local_index, original_index in enumerate(indices):
            prefix = f'features.{original_index}.'
            for key, value in state.items():
                if key.startswith(prefix):
                    mapped[f'{local_index}.{key[len(prefix):]}'] = value
                    consumed.add(key)
        getattr(network, target).load_state_dict(mapped, strict=True)
    if consumed != {key for key in state if key.startswith('features.')}:
        raise ValueError('Some pretrained ConvNeXt feature parameters were not mapped')
    return digest


class KANAINet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if int(cfg['in_channels']) != 3 or int(cfg['out_channels']) != 1:
            raise ValueError('The KAN-AINet comparison uses RGB images and one foreground logit')
        options = dict(cfg.get('kanainet') or {})
        pretrained = options.get('pretrained', True)
        if not isinstance(pretrained, bool):
            raise ValueError('kanainet.pretrained must be a boolean')
        assets = Path(options.get('assets_dir', 'pretrained/kanainet')).expanduser()
        if not assets.is_absolute():
            assets = ROOT / assets
        if pretrained and not (assets / WEIGHT_NAME).is_file():
            raise FileNotFoundError('KAN-AINet needs its real pretrained ConvNeXt-Tiny encoder. '
                                    'Run: python scripts/prepare_kanainet.py')
        from .network import KANACNet

        # Keep the original architecture; explicit local initialization avoids hidden downloads
        # and the upstream constructor automatically selecting GPU 0.
        self.network = KANACNet(in_channels=3, num_classes=1, base_channels=64,
                               use_pretrained_backbone=False, use_texture_pathway=True,
                               backbone='convnext_tiny', device='cpu')
        digest = load_pretrained_encoder(self.network, assets / WEIGHT_NAME) if pretrained else None
        self.train()
        self.comparison_config = {
            'method': 'KAN-AINet', 'upstream_class': 'KANACNet', 'spatial_dims': 2,
            'backbone': 'convnext_tiny', 'pretrained': pretrained, 'backbone_checkpoint_sha256': digest,
            'encoder_channels': [96, 192, 384, 768, 768], 'base_channels': 64,
            'encoder_kan_blocks': [1, 2, 3, 4], 'decoder_kan_blocks': [1, 2, 3, 4],
            'texture_pathway': True, 'deep_supervision': False,
            'auxiliary_heads': 'retained_but_unused_as_in_upstream_training_loop',
            'training_protocol': 'shared_project_binary_segmentation',
        }

    def forward(self, x):
        output = self.network(x)
        return output[0] if isinstance(output, tuple) else output


__all__ = ['KANAINet']
