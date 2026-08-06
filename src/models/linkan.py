import math

import torch
import torch.nn.functional as F
from torch import nn

from .fusion import (
    ConvNormActBlock,
    make_laplace,
    make_norm2d,
    make_skip_projection,
)
from .kan import DecoderConvBlock, EncoderConvBlock, KANBlock, KANLinear


class GlobalTokenMixer(nn.Module):
    """KAN-weighted global context used by the paper-era KIK block."""

    def __init__(self, channels, grid_size=5, fast_kan_init=True):
        super().__init__()
        self.channels = int(channels)
        self.norm = nn.LayerNorm(channels)
        self.score_kan = KANLinear(
            channels, 1, grid_size=grid_size, fast_init=fast_kan_init
        )
        self.value_kan = KANLinear(
            channels, channels, grid_size=grid_size, fast_init=fast_kan_init
        )
        self.output = nn.Sequential(
            nn.LayerNorm(channels * 2),
            nn.Linear(channels * 2, channels, bias=False),
        )

    def forward(self, sentence_tokens):
        batch, token_count, channels = sentence_tokens.shape
        normalized = self.norm(sentence_tokens)
        flat = normalized.reshape(batch * token_count, channels)
        scores = self.score_kan(flat).reshape(batch, token_count, 1)
        values = self.value_kan(flat).reshape(batch, token_count, channels)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(weights * values, dim=1, keepdim=True)
        context = context.expand(-1, token_count, -1)
        return self.output(torch.cat([normalized, context], dim=-1))


class KANInKANBlock(nn.Module):
    """Mean/max sentence pooling, global KAN mixing, and gated feedback."""

    def __init__(
        self,
        channels,
        window_size=8,
        use_inner=True,
        use_outer=True,
        feedback_mode="residual",
        drop_rate=0.0,
        drop_path_rate=0.0,
        grid_size=5,
        fast_kan_init=True,
        norm_type="group",
        local_scale_init=0.01,
        beta_init=0.0,
        grid_update_interval=0,
        grid_update_max_samples=1024,
    ):
        super().__init__()
        self.channels = int(channels)
        self.window_size = int(window_size)
        self.use_inner = bool(use_inner)
        self.use_outer = bool(use_outer)
        self.feedback_mode = str(feedback_mode).lower().replace("-", "_")
        if self.feedback_mode not in {"none", "fusion", "residual"}:
            raise ValueError(
                "feedback_mode must be one of {'none', 'fusion', 'residual'}."
            )

        # Paper KIK uses only alpha for the inner KAN residual and beta for
        # sentence-to-word feedback. The extra global/residual scales from an
        # intermediate implementation are intentionally not part of LINKAN.
        self.alpha = nn.Parameter(torch.tensor([float(local_scale_init)]))
        self.beta = nn.Parameter(torch.tensor([float(beta_init)]))
        self.inner_kan = KANBlock(
            dim=channels,
            drop=drop_rate,
            drop_path=drop_path_rate,
            grid_size=grid_size,
            fast_kan_init=fast_kan_init,
            norm_type=norm_type,
            grid_update_interval=grid_update_interval,
            grid_update_max_samples=grid_update_max_samples,
        )
        self.pool_projection = nn.Sequential(
            nn.LayerNorm(channels * 2),
            nn.Linear(channels * 2, channels, bias=False),
        )
        self.outer_dwconv = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                groups=channels,
                bias=True,
            ),
            make_norm2d(channels, norm_type),
        )
        self.global_token_mixer = GlobalTokenMixer(
            channels, grid_size=grid_size, fast_kan_init=fast_kan_init
        )
        self.sentence_projection = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, channels, bias=False),
        )
        self.feedback_gate = nn.Sequential(
            nn.LayerNorm(channels * 2),
            nn.Linear(channels * 2, channels, bias=True),
            nn.Sigmoid(),
        ) if self.feedback_mode == "residual" else None
        self.fusion = (
            nn.Sequential(
                nn.LayerNorm(channels * 2),
                nn.Linear(channels * 2, channels, bias=False),
            )
            if self.feedback_mode == "fusion"
            else None
        )

    def _partition(self, x):
        batch, channels, height, width = x.shape
        window = self.window_size
        pad_h = (window - height % window) % window
        pad_w = (window - width % window) % window
        padded = F.pad(x, (0, pad_w, 0, pad_h)) if pad_h or pad_w else x
        grid_h = padded.shape[-2] // window
        grid_w = padded.shape[-1] // window
        words = padded.permute(0, 2, 3, 1).reshape(
            batch, grid_h, window, grid_w, window, channels
        )
        words = words.permute(0, 1, 3, 2, 4, 5).reshape(
            batch * grid_h * grid_w, window * window, channels
        )
        return words, (batch, height, width, grid_h, grid_w)

    def _unpartition(self, words, shape):
        batch, height, width, grid_h, grid_w = shape
        window = self.window_size
        x = words.reshape(
            batch, grid_h, grid_w, window, window, self.channels
        )
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(
            batch, grid_h * window, grid_w * window, self.channels
        )
        return x[:, :height, :width].permute(0, 3, 1, 2).contiguous()

    def forward(self, x):
        words, shape = self._partition(x)
        batch, _, _, grid_h, grid_w = shape
        window_area = self.window_size * self.window_size

        if self.use_inner:
            inner_words = self.inner_kan(
                words, self.window_size, self.window_size
            )
            words = words + self.alpha * (inner_words - words)

        if self.use_outer:
            pooled = torch.cat(
                [words.mean(dim=1), words.amax(dim=1)], dim=-1
            )
            sentences = self.pool_projection(pooled).reshape(
                batch, grid_h * grid_w, self.channels
            )
            sentence_grid = sentences.transpose(1, 2).reshape(
                batch, self.channels, grid_h, grid_w
            )
            neighborhood = self.outer_dwconv(sentence_grid)
            neighborhood = neighborhood.flatten(2).transpose(1, 2)
            sentences = neighborhood + self.global_token_mixer(sentences)

            sentence_words = sentences.reshape(
                batch * grid_h * grid_w, 1, self.channels
            ).expand(-1, window_area, -1)
            pair = torch.cat([words, sentence_words], dim=-1)
            if self.feedback_mode == "residual":
                gate = self.feedback_gate(pair)
                words = words + self.beta * gate * self.sentence_projection(
                    sentence_words
                )
            elif self.feedback_mode == "fusion":
                words = words + self.beta * self.fusion(pair)

        return self._unpartition(words, shape)


class ChannelGate(nn.Module):
    def __init__(self, channels, reduction_ratio=16):
        super().__init__()
        hidden_channels = max(1, channels // reduction_ratio)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, hidden_channels),
            nn.ReLU(inplace=False),
            nn.Linear(hidden_channels, channels),
        )

    def forward(self, x):
        kernel = x.shape[-2:]
        average = self.mlp(F.avg_pool2d(x, kernel, stride=kernel))
        maximum = self.mlp(F.max_pool2d(x, kernel, stride=kernel))
        scale = torch.sigmoid(average + maximum)[:, :, None, None]
        return x * scale


class SpatialGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x):
        compressed = torch.cat(
            [x.amax(dim=1, keepdim=True), x.mean(dim=1, keepdim=True)],
            dim=1,
        )
        return x * torch.sigmoid(self.spatial(compressed))


class CBAM(nn.Module):
    """Channel-spatial recalibration used by the paper PBSF."""

    def __init__(self, channels):
        super().__init__()
        self.channel_gate = ChannelGate(channels)
        self.spatial_gate = SpatialGate()

    def forward(self, x):
        return self.spatial_gate(self.channel_gate(x))


class PBSFCore(nn.Module):
    def __init__(
        self,
        channels,
        pred_temperature=2.0,
        norm_type="group",
        use_recalibration=True,
        fusion_scale_init=0.1,
    ):
        super().__init__()
        self.pred_temperature = float(pred_temperature)
        probability = min(
            max(float(fusion_scale_init), 1e-6),
            1.0 - 1e-6,
        )
        self.fusion_scale_logit = nn.Parameter(
            torch.logit(torch.tensor(probability))
        )
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 3, 1, 1),
            make_norm2d(channels, norm_type),
            nn.ReLU(inplace=False),
        )
        self.attention = nn.Sequential(
            nn.Conv2d(channels, 1, 3, 1, 1),
            nn.Sigmoid(),
        )
        self.cbam = CBAM(channels) if bool(use_recalibration) else nn.Identity()

    def forward(self, edge_feature, skip_feature, prediction):
        probability = torch.sigmoid(
            prediction / max(self.pred_temperature, 1e-6)
        )
        conditioned_feature = skip_feature * (1.0 - probability)
        boundary = torch.abs(make_laplace(probability, 1))
        boundary = boundary / boundary.amax(
            dim=(-2, -1), keepdim=True
        ).clamp_min(1e-6)
        boundary_feature = skip_feature * boundary
        gradient_feature = (
            skip_feature * torch.sigmoid(edge_feature)
            if edge_feature is not None
            else torch.zeros_like(skip_feature)
        )
        fused = self.fusion_conv(
            torch.cat(
                [conditioned_feature, boundary_feature, gradient_feature],
                dim=1,
            )
        )
        attention = self.attention(fused)
        recalibrated = self.cbam(skip_feature + attention * fused)
        scale = torch.sigmoid(self.fusion_scale_logit)
        return skip_feature + scale * (recalibrated - skip_feature)


class PBSFAttentionFusion(nn.Module):
    def __init__(
        self,
        skip_channels,
        gradient_channels,
        out_channels,
        use_gradient=True,
        pred_temperature=2.0,
        norm_type="group",
        use_recalibration=True,
        fusion_scale_init=0.1,
    ):
        super().__init__()
        self.skip_projection = make_skip_projection(
            skip_channels,
            out_channels,
            norm_type,
        )
        self.pred_scale = nn.Parameter(torch.ones(1))
        self.edge_align = (
            nn.Conv2d(gradient_channels, out_channels, kernel_size=1)
            if bool(use_gradient)
            else None
        )
        self.pbsf_core = PBSFCore(
            out_channels,
            pred_temperature=pred_temperature,
            norm_type=norm_type,
            use_recalibration=use_recalibration,
            fusion_scale_init=fusion_scale_init,
        )

    def forward(
        self,
        skip_feature,
        gradient_feature,
        prediction,
    ):
        skip_feature = self.skip_projection(skip_feature)
        size = skip_feature.shape[-2:]
        prediction = F.interpolate(
            prediction, size=size, mode="bilinear", align_corners=False
        )
        prediction = prediction * self.pred_scale.clamp(0.25, 4.0)
        if self.edge_align is not None and gradient_feature is not None:
            gradient_feature = F.interpolate(
                gradient_feature, size=size, mode="bilinear", align_corners=False
            )
            gradient_feature = self.edge_align(gradient_feature)
        else:
            gradient_feature = None
        enhanced = self.pbsf_core(
            gradient_feature, skip_feature, prediction
        )
        return enhanced


class DirectionalGradientConv(nn.Module):
    """Learnable directional/cyclic gradient convolution used by MGPG."""

    def __init__(
        self,
        op_type,
        in_channels,
        out_channels,
        *,
        groups=1,
        stride=1,
        padding=1,
    ):
        super().__init__()
        self.op_type = str(op_type)
        self.stride = int(stride)
        self.padding = int(padding)
        self.groups = int(groups)
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, 3, 3)
        )
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def _weights(self):
        if self.op_type == "gd":
            mask_x = self.weight.new_tensor(
                [[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]
            )
            mask_y = self.weight.new_tensor(
                [[-1.0, -1.0, -1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
            )
            return (
                self.weight * mask_x.reshape(1, 1, 3, 3),
                self.weight * mask_y.reshape(1, 1, 3, 3),
            )
        shape = self.weight.shape
        flat = self.weight.reshape(shape[0], shape[1], 9)
        weight_x = (
            flat[:, :, [2, 0, 1, 5, 3, 4, 8, 6, 7]] - flat
        ).reshape(shape)
        weight_y = (
            flat[:, :, [6, 7, 8, 0, 1, 2, 3, 4, 5]] - flat
        ).reshape(shape)
        return weight_x, weight_y

    def forward(self, x):
        weight_x, weight_y = self._weights()
        kwargs = {
            "stride": self.stride,
            "padding": self.padding,
            "groups": self.groups,
        }
        gradient_x = F.conv2d(x, weight_x, **kwargs)
        gradient_y = F.conv2d(x, weight_y, **kwargs)
        return torch.sqrt(
            gradient_x.square() + gradient_y.square() + 1e-7
        )


class MGPGSpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        maximum = x.amax(dim=1, keepdim=True)
        attention = torch.sigmoid(self.conv(torch.cat([mean, maximum], dim=1)))
        return x * attention


class MGPGBlock(nn.Module):
    def __init__(self, op_type, in_channels, out_channels, stride=1):
        super().__init__()
        self.stride = int(stride)
        if self.stride > 1:
            self.pool = nn.MaxPool2d(2, 2)
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
        if op_type == "bam":
            self.conv1 = MGPGSpatialAttention()
        else:
            self.conv1 = DirectionalGradientConv(
                op_type,
                in_channels,
                in_channels,
                groups=in_channels,
            )
        self.conv2 = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        if self.stride > 1:
            x = self.pool(x)
        transformed = self.conv2(self.conv1(x))
        residual = self.shortcut(x) if self.stride > 1 else x
        return F.relu(transformed + residual, inplace=False)


class MGPGMapReduce(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.conv(x)


class MGPGNet(nn.Module):
    def __init__(self, inplane=80, reduce_channels=24):
        super().__init__()
        self.init_block = DirectionalGradientConv(
            "gd", 3, inplane
        )
        self.block1_1 = MGPGBlock("bam", inplane, inplane)
        self.block1_2 = MGPGBlock("cygd", inplane, inplane)
        self.block1_3 = MGPGBlock("bam", inplane, inplane)
        doubled = inplane * 2
        self.block2_1 = MGPGBlock(
            "gd", inplane, doubled, stride=2
        )
        self.conv_reduces = nn.ModuleList(
            [
                MGPGMapReduce(inplane, reduce_channels),
                MGPGMapReduce(doubled, reduce_channels),
            ]
        )

    def forward(self, x):
        size = x.shape[-2:]
        x = self.init_block(x)
        x1 = self.block1_3(self.block1_2(self.block1_1(x)))
        x2 = self.block2_1(x1)
        e1 = F.interpolate(
            self.conv_reduces[0](x1),
            size=size,
            mode="bilinear",
            align_corners=False,
        )
        e2 = F.interpolate(
            self.conv_reduces[1](x2),
            size=size,
            mode="bilinear",
            align_corners=False,
        )
        return torch.cat([e1, e2], dim=1)


class MultiScaleGradientPriorGeneration(nn.Module):
    def __init__(self, inplane=80, reduce_channels=24):
        super().__init__()
        self.edge_net = MGPGNet(inplane, reduce_channels)
        output_channels = reduce_channels * 2
        self.edge_head = nn.Conv2d(output_channels, 1, 1)
        self.output_channels = output_channels

    def forward(self, x):
        feature = self.edge_net(x)
        return {
            "g0": feature,
            "g1": F.avg_pool2d(feature, 2, 2),
            "g2": F.avg_pool2d(feature, 4, 4),
            "g3": F.avg_pool2d(feature, 8, 8),
            "g4": F.avg_pool2d(feature, 16, 16),
            "edge_logits": self.edge_head(feature),
        }


class LINKAN(nn.Module):
    """LINKAN with nested local-global KAN encoding and structure-prior-guided skip fusion."""

    def __init__(
        self,
        input_channels=3,
        num_classes=1,
        stage_channels=(64, 128, 256, 384, 512),
        norm_type="group",
        kik_positions="deep3",
        kik_use_inner=True,
        kik_use_outer=True,
        kik_feedback_mode="residual",
        kik_window_sizes=None,
        kik_local_scale_init=0.1,
        kik_beta_init=0.1,
        pbsf_use_recalibration=True,
        pbsf_pred_temperature=2.0,
        pbsf_fusion_scale_init=0.1,
        kan_drop_rate=0.0,
        kan_drop_path_rate=0.0,
        kan_grid_size=5,
        kan_grid_update_interval=0,
        kan_grid_update_max_samples=1024,
        kan_fast_init=True,
        mgpg_inplane=80,
        mgpg_reduce_channels=24,
        mgpg_output_channels=48,
        head_bias_init=-1.5,
    ):
        super().__init__()
        self.input_channels = int(input_channels)
        self.num_classes = int(num_classes)
        self.norm_type = norm_type
        self.kik_use_inner = bool(kik_use_inner)
        self.kik_use_outer = bool(kik_use_outer)
        self.kik_feedback_mode = str(kik_feedback_mode).strip().lower().replace("-", "_")
        self.kik_window_sizes = self._resolve_kik_stage_values(
            kik_window_sizes,
            default={"enc1": 8, "enc2": 8, "enc3": 8, "enc4": 8},
            minimum=1,
            name="kik_window_sizes",
        )
        self.kik_local_scale_init = float(kik_local_scale_init)
        self.kik_beta_init = float(kik_beta_init)
        if not self.kik_use_inner and not self.kik_use_outer:
            raise ValueError("LINKAN requires Inner KAN and/or Outer KAN when KAN-in-KAN is enabled.")
        self.kik_positions = self._resolve_kik_positions(kik_positions)
        self.pbsf_use_recalibration = bool(pbsf_use_recalibration)
        self.pbsf_pred_temperature = float(pbsf_pred_temperature)
        self.pbsf_fusion_scale_init = float(pbsf_fusion_scale_init)
        self.kan_grid_size = int(kan_grid_size)
        self.kan_grid_update_interval = max(int(kan_grid_update_interval), 0)
        self.kan_grid_update_max_samples = max(int(kan_grid_update_max_samples), 1)
        self.kan_fast_init = bool(kan_fast_init)
        self.mgpg_inplane = int(mgpg_inplane)
        self.mgpg_reduce_channels = int(mgpg_reduce_channels)
        self.mgpg_output_channels = int(mgpg_output_channels)
        self.head_bias_init = float(head_bias_init)

        self.channels = self._resolve_stage_channels(stage_channels)
        c1, c2, c3, c4, c5 = self.channels

        self.pool = nn.MaxPool2d(2, 2)
        self.encoder1 = EncoderConvBlock(self.input_channels, c1, norm_type=norm_type)
        self.encoder2 = EncoderConvBlock(c1, c2, norm_type=norm_type)
        self.encoder3 = EncoderConvBlock(c2, c3, norm_type=norm_type)
        self.enc1_semantic = self._make_kik_block("enc1", c1, drop_rate=kan_drop_rate)
        self.enc2_semantic = self._make_kik_block("enc2", c2, drop_rate=kan_drop_rate)
        self.enc3_semantic = self._make_kik_block("enc3", c3, drop_rate=kan_drop_rate)

        self.down4 = ConvNormActBlock(c3, c4, kernel_size=3, stride=2, norm_type=norm_type)
        self.enc4_semantic = self._make_kik_block(
            "enc4",
            c4,
            drop_rate=kan_drop_rate,
            drop_path_rate=kan_drop_path_rate,
        )
        self.down_bottleneck = ConvNormActBlock(c4, c5, kernel_size=3, stride=2, norm_type=norm_type)

        self.dec5 = DecoderConvBlock(c5, c5, norm_type=norm_type)
        self.up4_proj = DecoderConvBlock(c5, c4, norm_type=norm_type)
        self.up3_proj = DecoderConvBlock(c4, c3, norm_type=norm_type)
        self.up2_proj = DecoderConvBlock(c3, c2, norm_type=norm_type)
        self.up1_proj = DecoderConvBlock(c2, c1, norm_type=norm_type)
        self.up0_proj = DecoderConvBlock(c1, c1, norm_type=norm_type)

        gradient_prior_channels = (self.mgpg_output_channels,) * 5
        self.skip4 = self._make_skip_module(c4, gradient_prior_channels[4], c4)
        self.skip3 = self._make_skip_module(c3, gradient_prior_channels[3], c3)
        self.skip2 = self._make_skip_module(c2, gradient_prior_channels[2], c2)
        self.skip1 = self._make_skip_module(c1, gradient_prior_channels[1], c1)

        self.dec4 = DecoderConvBlock(c4 * 2, c4, norm_type=norm_type)
        self.dec3 = DecoderConvBlock(c3 * 2, c3, norm_type=norm_type)
        self.dec2 = DecoderConvBlock(c2 * 2, c2, norm_type=norm_type)
        self.dec1 = DecoderConvBlock(c1 * 2, c1, norm_type=norm_type)

        if self.mgpg_output_channels != self.mgpg_reduce_channels * 2:
            raise ValueError("LINKAN requires mgpg_output_channels == 2 * mgpg_reduce_channels.")
        self.gradient_prior_generator = MultiScaleGradientPriorGeneration(
            inplane=self.mgpg_inplane,
            reduce_channels=self.mgpg_reduce_channels,
        )
        self.segmentation_head = nn.Conv2d(c1, self.num_classes, kernel_size=1)
        self.prediction_head5 = nn.Conv2d(c5, self.num_classes, kernel_size=1)
        self.prediction_head4 = nn.Conv2d(c4, self.num_classes, kernel_size=1)
        self.prediction_head3 = nn.Conv2d(c3, self.num_classes, kernel_size=1)
        self.prediction_head2 = nn.Conv2d(c2, self.num_classes, kernel_size=1)

        self.apply(self._init_weights)
        self._init_heads()

    @staticmethod
    def _resolve_stage_channels(stage_channels):
        channels = tuple(int(item) for item in stage_channels)
        if len(channels) != 5:
            raise ValueError(f"stage_channels must contain 5 values, got {channels}")
        if any(channel < 16 for channel in channels):
            raise ValueError(f"stage_channels values must be >= 16, got {channels}")
        return channels

    @staticmethod
    def _parse_name_list(value):
        if isinstance(value, str):
            value = value.replace(",", " ").split()
        return [str(item).strip().lower() for item in value if str(item).strip()]

    @classmethod
    def _resolve_kik_positions(cls, kik_positions):
        if kik_positions is None:
            return ("enc2", "enc3", "enc4")
        positions = cls._parse_name_list(kik_positions)
        aliases = {
            "none": (),
            "deep2": ("enc3", "enc4"),
            "deep3": ("enc2", "enc3", "enc4"),
            "all4": ("enc1", "enc2", "enc3", "enc4"),
            "encoder": ("enc1", "enc2", "enc3", "enc4"),
            "all": ("enc1", "enc2", "enc3", "enc4"),
        }
        if len(positions) == 1 and positions[0] in aliases:
            return aliases[positions[0]]
        valid = {"enc1", "enc2", "enc3", "enc4"}
        unknown = [item for item in positions if item not in valid]
        if unknown:
            available = ", ".join(sorted(valid | set(aliases)))
            raise ValueError(f"Unsupported KAN-in-KAN position(s): {unknown}. Available: {available}")
        return tuple(dict.fromkeys(positions))

    @staticmethod
    def _resolve_kik_stage_values(values, default, minimum, name):
        if values is None:
            resolved = dict(default)
        elif isinstance(values, dict):
            resolved = dict(default)
            resolved.update({str(key): int(value) for key, value in values.items()})
        elif isinstance(values, (list, tuple)):
            if len(values) != 4:
                raise ValueError(f"{name} must contain four values for enc1..enc4.")
            resolved = dict(zip(("enc1", "enc2", "enc3", "enc4"), map(int, values)))
        else:
            resolved = {position: int(values) for position in ("enc1", "enc2", "enc3", "enc4")}
        unknown = set(resolved) - {"enc1", "enc2", "enc3", "enc4"}
        if unknown:
            raise ValueError(f"Unsupported {name} stage(s): {sorted(unknown)}")
        if any(value < minimum for value in resolved.values()):
            raise ValueError(f"{name} values must be >= {minimum}, got {resolved}")
        return resolved

    def _make_skip_module(self, skip_channels, gradient_channels, out_channels):
        return PBSFAttentionFusion(
            skip_channels,
            gradient_channels,
            out_channels,
            use_gradient=True,
            pred_temperature=self.pbsf_pred_temperature,
            norm_type=self.norm_type,
            use_recalibration=self.pbsf_use_recalibration,
            fusion_scale_init=self.pbsf_fusion_scale_init,
        )

    def _make_kik_block(self, position, channels, drop_rate=0.0, drop_path_rate=0.0):
        if position not in self.kik_positions:
            return nn.Identity()
        return KANInKANBlock(
            channels,
            window_size=self.kik_window_sizes[position],
            use_inner=self.kik_use_inner,
            use_outer=self.kik_use_outer,
            feedback_mode=self.kik_feedback_mode,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
            grid_size=self.kan_grid_size,
            fast_kan_init=self.kan_fast_init,
            norm_type=self.norm_type,
            local_scale_init=self.kik_local_scale_init,
            beta_init=self.kik_beta_init,
            grid_update_interval=self.kan_grid_update_interval,
            grid_update_max_samples=self.kan_grid_update_max_samples,
        )

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Conv2d):
            fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
            fan_out //= module.groups
            module.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()

    def _init_heads(self):
        for layer in (
            self.segmentation_head,
            self.prediction_head5,
            self.prediction_head4,
            self.prediction_head3,
            self.prediction_head2,
        ):
            if layer is None:
                continue
            if layer.bias is not None:
                layer.bias.data.fill_(self.head_bias_init)
            nn.init.kaiming_uniform_(layer.weight, mode="fan_in", nonlinearity="linear")
        if isinstance(self.gradient_prior_generator, MultiScaleGradientPriorGeneration):
            # Start edge supervision from a calibrated 0-logit prediction. This
            # prevents randomly scaled MGPG features from dominating step one.
            nn.init.zeros_(self.gradient_prior_generator.edge_head.weight)
            nn.init.zeros_(self.gradient_prior_generator.edge_head.bias)

    @staticmethod
    def _resize_logits(logits, size):
        if logits.shape[-2:] == size:
            return logits
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)

    def _encode(self, x):
        t1 = self.enc1_semantic(F.relu(self.pool(self.encoder1(x)), inplace=False))
        t2 = self.enc2_semantic(F.relu(self.pool(self.encoder2(t1)), inplace=False))
        t3 = self.enc3_semantic(F.relu(self.pool(self.encoder3(t2)), inplace=False))
        t4 = self.enc4_semantic(self.down4(t3))
        bottleneck = self.down_bottleneck(t4)
        return t1, t2, t3, t4, bottleneck

    @staticmethod
    def _upsample_to(x, target):
        return F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)

    def _apply_skip(
        self,
        module,
        skip,
        gradient_feat=None,
        pred=None,
    ):
        return module(skip, gradient_feat, pred)

    def _decode(self, features, mgpg_features):
        t1, t2, t3, t4, bottleneck = features
        d5 = self.dec5(bottleneck)
        d4 = self._upsample_to(self.up4_proj(d5), t4)
        coarse_prediction5 = self._resize_logits(
            self.prediction_head5(d5.detach()), d4.shape[-2:]
        )
        s4 = self._apply_skip(
            self.skip4,
            t4,
            mgpg_features["g4"],
            coarse_prediction5,
        )
        d4 = self.dec4(torch.cat([d4, s4], dim=1))
        coarse_prediction4 = self.prediction_head4(d4.detach())

        d3 = self._upsample_to(self.up3_proj(d4), t3)
        s3 = self._apply_skip(
            self.skip3,
            t3,
            mgpg_features["g3"],
            coarse_prediction4,
        )
        d3 = self.dec3(torch.cat([d3, s3], dim=1))
        coarse_prediction3 = self.prediction_head3(d3.detach())

        d2 = self._upsample_to(self.up2_proj(d3), t2)
        s2 = self._apply_skip(
            self.skip2,
            t2,
            mgpg_features["g2"],
            coarse_prediction3,
        )
        d2 = self.dec2(torch.cat([d2, s2], dim=1))
        coarse_prediction2 = self.prediction_head2(d2.detach())

        d1 = self._upsample_to(self.up1_proj(d2), t1)
        s1 = self._apply_skip(
            self.skip1,
            t1,
            mgpg_features["g1"],
            coarse_prediction2,
        )
        d1 = self.dec1(torch.cat([d1, s1], dim=1))

        d0 = F.interpolate(self.up0_proj(d1), scale_factor=2, mode="bilinear", align_corners=False)
        coarse_logits = (coarse_prediction5, coarse_prediction4)
        return d0, d1, d2, d3, d4, coarse_logits

    def forward(self, x):
        input_size = x.shape[-2:]
        mgpg_features = self.gradient_prior_generator(x)
        features = self._encode(x)
        d0, d1, d2, d3, d4, coarse_logits = self._decode(features, mgpg_features)
        logits = self._resize_logits(self.segmentation_head(d0), input_size)
        edge_logits = self._resize_logits(mgpg_features["edge_logits"], input_size)
        aux_d3 = self._resize_logits(self.prediction_head3(d3), input_size)
        return {
            "main": logits,
            "aux_d2": None,
            "aux_d3": aux_d3,
            "edge_logits": edge_logits,
            "coarse_logits": tuple(
                self._resize_logits(value, input_size) for value in coarse_logits
            ) if coarse_logits else None,
        }

__all__ = ["LINKAN"]
