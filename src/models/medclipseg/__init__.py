"""Official UniMedCLIP MedCLIPSeg adapted to the shared segmentation contract."""

from pathlib import Path
from types import SimpleNamespace
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from src import PROJECT_ROOT
PROMPTS = {
    'busi': 'An ultrasound image of a breast tumor.',
    'glas': 'A histopathology image of colorectal glands.',
    'cvc': 'A colonoscopy image of a colorectal polyp.',
    'brisc': 'A brain MRI image of a brain tumor.',
    'isic': 'A dermoscopy image of a skin lesion.',
}


def _path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _task_prompt(cfg, options):
    if options.get('prompt') is not None:
        if not isinstance(options['prompt'], str) or not options['prompt'].strip():
            raise ValueError('medclipseg.prompt must be a nonempty string')
        return options['prompt'].strip()
    dataset = str(cfg.get('dataset_name', '')).lower()
    if dataset not in PROMPTS:
        dataset = Path(str(cfg.get('data_root', '')).replace('\\', '/')).parent.name.lower()
    if dataset not in PROMPTS:
        raise ValueError('Cannot identify the segmentation task; set model.medclipseg.prompt in the dataset YAML')
    return PROMPTS[dataset]


class MedCLIPSeg(nn.Module):
    uses_model_aux_loss = True
    stochastic_inference = True
    comparison_input_size = 224

    def __init__(self, cfg):
        super().__init__()
        if int(cfg['in_channels']) != 3 or int(cfg['out_channels']) != 1:
            raise ValueError('MedCLIPSeg comparison requires RGB input and one binary foreground output')
        options = dict(cfg.get('medclipseg') or {})
        assets = _path(options.get('assets_dir', 'pretrained/medclipseg'))
        checkpoint_path = assets / 'unimed_clip_vit_b16.pt'
        text_path = assets / 'biomedbert'
        if not checkpoint_path.is_file() or not all((text_path / name).is_file() for name in ('config.json', 'vocab.txt')):
            raise FileNotFoundError('MedCLIPSeg needs its real UniMedCLIP backbone and offline tokenizer. '
                                    'Run: python scripts/prepare_medclipseg.py; or set medclipseg.assets_dir.')
        try:
            from .vendor.model import CLIP
            from .network import CustomCLIP
            from transformers import AutoConfig
        except (ImportError, OSError) as error:
            raise ImportError('Install the optional dependencies: python -m pip install -r requirements/medclipseg.txt. '
                              'No substitute or random frozen backbone is used.') from error
        text_config = AutoConfig.from_pretrained(str(text_path), local_files_only=True)
        if (text_config.hidden_size, text_config.num_hidden_layers) != (768, 12):
            raise ValueError('Expected the official 12-layer, width-768 BiomedBERT configuration')
        self.prompt = _task_prompt(cfg, options)
        self.eval_samples = int(options.get('eval_samples', 30))
        self.contrastive_weight = float(options.get('contrastive_weight', 0.1))
        if self.eval_samples < 1 or not math.isfinite(self.contrastive_weight) or self.contrastive_weight < 0:
            raise ValueError('eval_samples must be positive and contrastive_weight finite and nonnegative')
        checkpoint_hash = hashlib.sha256()
        with checkpoint_path.open('rb') as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                checkpoint_hash.update(block)
        checkpoint_sha256 = checkpoint_hash.hexdigest()
        if checkpoint_sha256 != 'bfdce18ca2473c56717d114f838d9fbd1601f3a4ca398d0e40d92f662a2f2842':
            raise ValueError('UniMedCLIP backbone SHA-256 mismatch; run scripts/prepare_medclipseg.py to obtain the official asset')
        backbone = CLIP(embed_dim=512, vision_cfg={'image_size': 224, 'layers': 12, 'width': 768, 'patch_size': 16},
                        text_cfg={'context_length': 77, 'vocab_size': 49408, 'width': 512, 'heads': 8, 'layers': 12},
                        quick_gelu=True, text_encoder_name=str(text_path))
        # The official file also stores training state; mmap avoids materializing its optimizer tensors.
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False, mmap=True)
        state = checkpoint.get('state_dict', checkpoint)
        if not isinstance(state, dict) or not state:
            raise ValueError('Official UniMedCLIP checkpoint has no nonempty state_dict')
        if all(key.startswith('module.') for key in state):
            state = {key[7:]: value for key, value in state.items()}
        # Older transformers persisted this deterministic buffer; newer BERT
        # recreates it as nonpersistent. Never discard learned encoder weights.
        position_key = 'text_encoder.transformer.embeddings.position_ids'
        if position_key in state and position_key not in backbone.state_dict():
            expected = backbone.text_encoder.transformer.embeddings.position_ids
            if not torch.equal(state[position_key], expected.cpu()):
                raise ValueError('Unexpected BiomedBERT position_ids in the official checkpoint')
            state = dict(state)
            del state[position_key]
        backbone.load_state_dict(state, strict=True)
        del checkpoint, state
        upstream_cfg = SimpleNamespace(
            MODEL=SimpleNamespace(BACKBONE='ViT-B/16', TEMPERATURE=0.2,
                                  LAYERS=list(range(1, 11)), ADAPTER_DIM=256, NUM_UPSCALE=2,
                                  BETA=2.35, GATE_INIT=0.0, DEVICE='cpu', TEXT_ENCODER=str(text_path)),
            DATASET=SimpleNamespace(SIZE=224))
        self.network = CustomCLIP(upstream_cfg, backbone.float())
        for name, parameter in self.network.named_parameters():
            parameter.requires_grad_(any(part in name for part in ('pvl_adapters', 'mask_head', 'upscale')))
        normalization = cfg.get('normalize', False)
        enabled = bool(normalization) and (not isinstance(normalization, dict) or normalization.get('enabled', True))
        source_mean = normalization.get('mean', [0.485, 0.456, 0.406]) if isinstance(normalization, dict) else [0.485, 0.456, 0.406]
        source_std = normalization.get('std', [0.229, 0.224, 0.225]) if isinstance(normalization, dict) else [0.229, 0.224, 0.225]
        if not enabled:
            source_mean, source_std = [0, 0, 0], [1, 1, 1]
        for name, value in (('source_mean', source_mean), ('source_std', source_std),
                            ('target_mean', [0.485, 0.456, 0.406]), ('target_std', [0.229, 0.224, 0.225])):
            self.register_buffer(name, torch.tensor(value).view(1, 3, 1, 1), persistent=False)
        self.comparison_config = {
            'method': 'MedCLIPSeg', 'backbone': 'UniMedCLIP ViT-B/16 + BiomedBERT',
            'pretrained': True, 'backbone_checkpoint_sha256': checkpoint_sha256,
            'prompt': self.prompt, 'prompt_source': 'fixed_task_level_no_per_image_labels',
            'fusion_layers': list(range(1, 11)), 'adapter_dim': 256, 'model_input_hw': [224, 224],
            'eval_samples': self.eval_samples, 'contrastive_loss_weight': self.contrastive_weight,
            'inference_rng_seed': int(cfg.get('seed', 42)),
            'prediction': 'mean_sigmoid_then_logit', 'normalization': 'ImageNet RGB, as in upstream dataloader',
            'training_protocol': 'shared_project_segmentation_plus_official_soft_contrastive_loss',
        }

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError('MedCLIPSeg expects NCHW RGB images')
        size = x.shape[-2:]
        image = ((x * self.source_std + self.source_mean) - self.target_mean) / self.target_std
        image = F.interpolate(image, (224, 224), mode='bilinear', align_corners=False)
        self.network.device = image.device
        text = [self.prompt] * image.shape[0]
        if self.training:
            logits, contrastive = self.network(image, text)
            main = F.interpolate(logits[:, None], size, mode='bilinear', align_corners=False)
            return {'main': main, 'model_aux_loss': contrastive, 'model_aux_weight': self.contrastive_weight}
        samples = self.network(image, text, num_samples=self.eval_samples)
        # Match upstream testing: average probabilities, not logits, then restore the shared grid.
        probability = samples.sigmoid().mean(dim=0)[:, None]
        probability = F.interpolate(probability, size, mode='bilinear', align_corners=False)
        return {'main': torch.logit(probability.clamp(1e-6, 1 - 1e-6))}


__all__ = ['MedCLIPSeg']
