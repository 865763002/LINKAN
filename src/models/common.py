import torch
import torch.nn as nn
import torch.nn.functional as F


def match_size(x, ref):
    if x.shape[-2:] == ref.shape[-2:]:
        return x
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


def resize_to_input(logits, x):
    if logits.shape[-2:] == x.shape[-2:]:
        return logits
    return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, norm="batch"):
        super().__init__()
        norm_layer = nn.BatchNorm2d if norm == "batch" else nn.InstanceNorm2d
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            norm_layer(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            norm_layer(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, norm="instance"):
        super().__init__()
        norm_layer = nn.InstanceNorm2d if norm == "instance" else nn.BatchNorm2d
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            norm_layer(out_ch),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            norm_layer(out_ch),
        )
        self.skip = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(self.conv(x) + self.skip(x))


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, norm="batch", residual=False):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        block_in = out_ch + skip_ch
        self.block = ResidualBlock(block_in, out_ch, norm=norm) if residual else ConvBlock(block_in, out_ch, norm=norm)

    def forward(self, x, skip):
        x = self.up(x)
        x = match_size(x, skip)
        return self.block(torch.cat([skip, x], dim=1))


class UnifiedOutputAdapter(nn.Module):
    """Expose one stable output contract for every segmentation architecture."""

    OUTPUT_KEYS = ("main", "aux_d2", "aux_d3", "edge_logits", "coarse_logits")

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        output = self.model(x)
        if isinstance(output, dict) and "main" in output:
            result = {key: output.get(key) for key in self.OUTPUT_KEYS}
            if "model_aux_loss" in output:
                result.update(model_aux_loss=output["model_aux_loss"],
                              model_aux_weight=output.get("model_aux_weight", 1.0))
            return result
        if isinstance(output, dict):
            main = output.get("out", output.get("seg", next(iter(output.values()))))
        elif isinstance(output, (list, tuple)):
            main = output[0]
        else:
            main = output
        return {
            "main": main,
            "aux_d2": None,
            "aux_d3": None,
            "edge_logits": None,
            "coarse_logits": None,
        }


def model_architecture_contract(model):
    """Record the instantiated architecture, independently of configuration labels."""
    core = getattr(model, "model", model)
    contract = {"model_class": type(core).__name__}
    mamba_layer = getattr(core, "mamba_layer", None)
    if mamba_layer is not None and hasattr(mamba_layer, "mamba_backend"):
        contract["mamba_backend"] = mamba_layer.mamba_backend
    if hasattr(core, "decoder_type"):
        contract.update(
            encoder_type=core.encoder_type,
            decoder_type=core.decoder_type,
            skip_fusion_type=core.skip_fusion_type,
            pbsf_fusion_type=core.pbsf_fusion_type if core.use_pbsf else None,
            skip_module_classes={
                name: type(getattr(core, name)).__name__
                for name in ("skip1", "skip2", "skip3", "skip4")
            },
        )
    if hasattr(core, "gradient_prior_generator"):
        prior = core.gradient_prior_generator
        contract["gradient_prior_type"] = core.gradient_prior_type
        contract["gradient_prior_class"] = type(prior).__name__ if prior is not None else None
    if hasattr(core, "mgpg_guidance_config"):
        contract["mgpg_guidance"] = dict(core.mgpg_guidance_config)
    if hasattr(core, "comparison_config"):
        contract["comparison_config"] = dict(core.comparison_config)
    return contract


def model_input_contract(model, cfg):
    """Describe preprocessing size separately from official adapters' resizing."""
    from .official.adapter import OutputAdapter

    size = cfg.get("crop") or cfg["resize"]
    data_hw = [int(size), int(size)] if isinstance(size, int) else list(map(int, size))
    adapters = []
    for name, module in model.named_modules():
        if isinstance(module, OutputAdapter) and module.model_size is not None:
            adapters.append({"module": name, "input_hw": [int(module.model_size)] * 2})
        elif getattr(module, "comparison_input_size", None) is not None:
            adapters.append({"module": name, "input_hw": [int(module.comparison_input_size)] * 2})
    encoder = getattr(getattr(model, "model", model), "encoder", None)
    base_size = getattr(encoder, "base_image_size", None)
    return {"data_input_hw": data_hw,
            "adapter_input_sizes": adapters,
            "nested_kan_base_image_hw": list(base_size) if base_size is not None else None}


class AttentionGate(nn.Module):
    def __init__(self, gate_ch, skip_ch, inter_ch):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(gate_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.skip = nn.Sequential(nn.Conv2d(skip_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1), nn.Sigmoid())

    def forward(self, gate, skip):
        gate = match_size(gate, skip)
        alpha = self.psi(F.relu(self.gate(gate) + self.skip(skip), inplace=True))
        return skip * alpha


class ChannelMLP(nn.Module):
    def __init__(self, channels, expansion=2):
        super().__init__()
        hidden = channels * expansion
        self.norm = nn.LayerNorm(channels)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)

    def forward(self, x):
        b, c, h, w = x.shape
        y = x.flatten(2).transpose(1, 2)
        y = self.fc1(self.norm(y))
        y = F.gelu(y)
        y = y.transpose(1, 2).reshape(b, c * 2, h, w)
        y = self.dwconv(y).flatten(2).transpose(1, 2)
        y = self.fc2(y).transpose(1, 2).reshape(b, c, h, w)
        return x + y
