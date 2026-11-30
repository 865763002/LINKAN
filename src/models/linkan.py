import math

import torch
import torch.nn.functional as F
from torch import nn

from src.models.fusion import (
    AttentionGateFusion,
    ConvNormActBlock,
    FixedMultiScaleSobelPrior,
    SkipProjectionOnly,
    _make_norm2d,
    make_skip_projection,
    make_laplace,
)
from src.models.kan import DecoderConvBlock, EncoderConvBlock, KANBlock, KANLinear, replace_kan_projections


class GlobalTokenMixer(nn.Module):
    """Pooled global context retained only for the legacy window encoder."""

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
    """Legacy window KIK with pooled sentences and gated feedback."""

    def __init__(
        self,
        channels,
        window_size=8,
        use_inner=True,
        use_outer=True,
        feedback_mode="residual",
        drop_rate=0.0,
        drop_path_rate=0.0,
        use_kan=True,
        mixer_type=None,
        grid_size=5,
        fast_kan_init=True,
        norm_type="group",
        local_scale_init=0.01,
        global_scale_init=0.01,
        beta_init=0.0,
        residual_scale_init=0.1,
        grid_update_interval=0,
        grid_update_max_samples=1024,
        inner_projection=None,
        outer_projection="kan",
        spline_order=3,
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
            no_kan=not bool(use_kan),
            mixer_type=mixer_type,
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
            _make_norm2d(channels, norm_type),
        )
        self.global_token_mixer = GlobalTokenMixer(
            channels, grid_size=grid_size, fast_kan_init=fast_kan_init
        )
        replace_kan_projections(
            self.inner_kan, inner_projection or "kan", spline_order
        )
        replace_kan_projections(self.global_token_mixer, outer_projection, spline_order)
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


class PBSFGatedFusion(nn.Module):
    """Decoder-conditioned selection with boundary-limited structural protection."""

    def __init__(self, skip_channels, decoder_channels, gradient_channels, out_channels,
                 gate_channels=32, alpha_init=0.1, norm_type="group", use_gradient=True,
                 protection_mode="learned"):
        super().__init__()
        width = int(gate_channels)
        if width < 8 or width % 8:
            raise ValueError("PBSF gate_channels must be a positive multiple of 8.")
        if not 0.0 < float(alpha_init) < 1.0:
            raise ValueError("PBSF alpha_init must be between zero and one.")
        if protection_mode not in {"none", "boundary", "learned"}:
            raise ValueError("PBSF protection_mode must be none, boundary or learned.")
        self.protection_mode = protection_mode if use_gradient else "none"
        self.gate_channels = width
        self.skip_projection = make_skip_projection(skip_channels, out_channels, norm_type)

        def projection(channels):
            return nn.Sequential(nn.Conv2d(channels, width, 1, bias=False),
                                 _make_norm2d(width, norm_type))

        def gate_head():
            return nn.Sequential(
                nn.Conv2d(2 * width, width, 1, bias=False),
                _make_norm2d(width, norm_type), nn.SiLU(),
                nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
                _make_norm2d(width, norm_type), nn.SiLU(),
                nn.Conv2d(width, 1, 1), nn.Sigmoid(),
            )

        self.encoder_projection = projection(skip_channels)
        self.decoder_projection = projection(decoder_channels)
        self.semantic_gate = gate_head()
        self.gradient_projection = projection(gradient_channels) if self.protection_mode == "learned" else None
        self.reliability_gate = gate_head() if self.protection_mode == "learned" else None
        self.alpha_logit = nn.Parameter(torch.logit(torch.tensor(float(alpha_init))))

    @staticmethod
    def combine_gates(semantic, boundary, reliability, alpha):
        protection = boundary * reliability
        combined = semantic + (1.0 - semantic) * protection
        modulation = 1.0 - alpha * (1.0 - combined)
        return protection, combined, modulation

    @staticmethod
    def _align(feature, size):
        if feature.shape[-2:] == size:
            return feature
        return F.interpolate(feature, size=size, mode="bilinear", align_corners=False)

    def forward(self, skip_feature, decoder_feature, gradient_feature=None,
                boundary_probability=None, *, return_gates=False):
        size = skip_feature.shape[-2:]
        encoder = self.encoder_projection(skip_feature)
        decoder = self.decoder_projection(self._align(decoder_feature, size))
        semantic = self.semantic_gate(torch.cat([encoder, decoder], dim=1))
        boundary = torch.zeros_like(semantic)
        reliability = torch.zeros_like(semantic)
        if self.protection_mode != "none":
            if boundary_probability is None:
                raise ValueError("Gated PBSF structural protection requires a boundary probability map.")
            if boundary_probability.shape[1] != 1:
                raise ValueError("PBSF boundary_probability must have one channel.")
            # Only edge supervision trains the boundary head; G still receives
            # segmentation gradients through the learned acceptance branch.
            boundary = boundary_probability.detach().clamp(0.0, 1.0)
            if all(source >= target for source, target in zip(boundary.shape[-2:], size)):
                boundary = F.adaptive_max_pool2d(boundary, size)
            else:
                boundary = self._align(boundary, size)
            if self.protection_mode == "learned":
                if gradient_feature is None:
                    raise ValueError("Learned PBSF protection requires MGPG/structural features.")
                gradient = self.gradient_projection(self._align(gradient_feature, size))
                reliability = self.reliability_gate(torch.cat([decoder, gradient], dim=1))
            else:
                reliability = torch.ones_like(semantic)
        alpha = torch.sigmoid(self.alpha_logit)
        protection, combined, modulation = self.combine_gates(semantic, boundary, reliability, alpha)
        output = self.skip_projection(skip_feature) * modulation
        if return_gates:
            return output, {"semantic": semantic, "boundary": boundary,
                            "reliability": reliability, "protection": protection,
                            "combined": combined, "modulation": modulation, "alpha": alpha}
        return output


class DirectionalGradientConv(nn.Module):
    """Historical learnable directional/cyclic gradient convolution."""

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
        if self.op_type == "plain":
            return F.conv2d(x, self.weight, stride=self.stride,
                            padding=self.padding, groups=self.groups)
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


class SingleLevelKANBlock(nn.Module):
    """Apply one ordinary KAN block to all spatial tokens at a feature level."""

    def __init__(
        self,
        channels,
        drop_rate=0.0,
        drop_path_rate=0.0,
        use_kan=True,
        mixer_type=None,
        grid_size=5,
        fast_kan_init=False,
        norm_type="group",
        grid_update_interval=0,
        grid_update_max_samples=1024,
    ):
        super().__init__()
        self.block = KANBlock(
            dim=channels,
            drop=drop_rate,
            drop_path=drop_path_rate,
            no_kan=not bool(use_kan),
            mixer_type=mixer_type,
            grid_size=grid_size,
            fast_kan_init=fast_kan_init,
            norm_type=norm_type,
            grid_update_interval=grid_update_interval,
            grid_update_max_samples=grid_update_max_samples,
        )

    def forward(self, x):
        batch, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        tokens = self.block(tokens, height, width)
        return tokens.transpose(1, 2).reshape(batch, channels, height, width)


class SemanticGradientGate(nn.Module):
    """Spatial gradient modulation conditioned on the projected KIK features."""

    def __init__(self, gradient_channels, width, strength_init, norm_type):
        super().__init__()
        self.gradient_projection = nn.Sequential(
            nn.Conv2d(gradient_channels, width, 1, bias=False),
            _make_norm2d(width, norm_type),
        )
        self.gate_head = nn.Sequential(
            nn.Conv2d(2 * width, width, 1, bias=False),
            _make_norm2d(width, norm_type), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            _make_norm2d(width, norm_type), nn.SiLU(),
            nn.Conv2d(width, 1, 1),
        )
        # Small, nonzero weights keep the modulation close to identity while
        # allowing gradients to reach the semantic projections on step one.
        nn.init.normal_(self.gate_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.gate_head[-1].bias)
        self.strength_logit = nn.Parameter(torch.tensor(
            math.log(strength_init / (1.0 - strength_init))))

    def forward(self, gradient, semantic_features):
        size = gradient.shape[-2:]
        context = sum(F.interpolate(feature, size=size, mode="bilinear", align_corners=False)
                      for feature in semantic_features) / len(semantic_features)
        joint = torch.cat((self.gradient_projection(gradient), context), dim=1)
        gate = self.gate_head(joint).sigmoid()
        # At strength=0.1, the scale stays in [0.9, 1.1]. Training can increase
        # the strength, but this residual path never directly masks features out.
        modulation = 1.0 + self.strength_logit.sigmoid() * (2.0 * gate - 1.0)
        return gradient * modulation, gate, modulation


class KIKGuidedMGPG(nn.Module):
    """Original gradient extraction, KIK guidance, gates, then original outputs."""

    def __init__(self, original, semantic_channels, width=32, strength_init=0.1,
                 norm_type="group"):
        super().__init__()
        if not isinstance(width, int) or isinstance(width, bool) or width < 8 or width % 8:
            raise ValueError("MGPG guidance width must be a positive multiple of 8.")
        strength_init = float(strength_init)
        if not math.isfinite(strength_init) or not 0 < strength_init < 1:
            raise ValueError("MGPG guidance strength_init must be between zero and one.")
        if len(semantic_channels) != 3:
            raise ValueError("MGPG guidance requires enc2, enc3 and enc4 features.")
        # Reuse the initialized original modules, preserving all shared weights
        # and the edge_net / edge_head checkpoint key paths.
        self.edge_net = original.edge_net
        self.edge_head = original.edge_head
        self.output_channels = original.output_channels
        self.semantic_channels = tuple(semantic_channels)
        self.config = {
            "sources": ["enc2", "enc3", "enc4"],
            "semantic_channels": list(semantic_channels),
            "width": width, "strength_init": strength_init,
            "gate_scales": [1, 2], "modulation": "bounded_residual",
            "detach_semantics": False,
        }
        self.semantic_projections = nn.ModuleList([
            nn.Sequential(nn.Conv2d(channels, width, 1, bias=False),
                          _make_norm2d(width, norm_type), nn.SiLU())
            for channels in semantic_channels
        ])
        gradient_channels = [layer.conv.in_channels for layer in self.edge_net.conv_reduces]
        self.guidance_gates = nn.ModuleList([
            SemanticGradientGate(channels, width, strength_init, norm_type)
            for channels in gradient_channels
        ])

    def forward(self, x, semantic_features, *, return_gates=False):
        if len(semantic_features) != 3:
            raise ValueError("MGPG guidance requires exactly three KIK feature maps.")
        for feature, channels in zip(semantic_features, self.semantic_channels):
            if feature.ndim != 4 or feature.shape[:2] != (x.shape[0], channels):
                raise ValueError("KIK feature batch/channels do not match MGPG guidance.")
        # Step 1: retain the original two-scale gradient extraction.
        net = self.edge_net
        initial = net.init_block(x)
        fine = net.block1_3(net.block1_2(net.block1_1(initial)))
        coarse = net.block2_1(fine)
        # Step 2: semantic compression at native KIK resolutions, with gradients
        # flowing back into KIK through this branch as well as the main decoder.
        semantics = [projection(feature) for projection, feature in
                     zip(self.semantic_projections, semantic_features)]
        # Step 3: jointly condition each native gradient scale on KIK semantics.
        fine, fine_gate, fine_modulation = self.guidance_gates[0](fine, semantics)
        coarse, coarse_gate, coarse_modulation = self.guidance_gates[1](coarse, semantics)
        # Step 4: preserve the original concatenation, pyramid and edge head.
        feature = torch.cat([
            F.interpolate(reduce(value), size=x.shape[-2:], mode="bilinear", align_corners=False)
            for reduce, value in zip(net.conv_reduces, (fine, coarse))
        ], dim=1)
        output = {
            "g0": feature,
            "g1": F.avg_pool2d(feature, 2, 2),
            "g2": F.avg_pool2d(feature, 4, 4),
            "g3": F.avg_pool2d(feature, 8, 8),
            "g4": F.avg_pool2d(feature, 16, 16),
            "edge_logits": self.edge_head(feature),
        }
        if return_gates:
            output["guidance_gates"] = (fine_gate, coarse_gate)
            output["guidance_modulations"] = (fine_modulation, coarse_modulation)
        return output


class LINKAN(nn.Module):
    """Window-based KAN-in-KAN encoder with MGPG and PBSF skip fusion."""

    def __init__(
        self,
        input_channels=3,
        num_classes=1,
        in_channels=None,
        in_ch=None,
        out_ch=None,
        stage_channels=None,
        encoder_type="legacy",
        decoder_type="legacy",
        norm_type="group",
        use_kik=True,
        kik_block_type="kik",
        kik_positions="deep3",
        kik_use_inner=True,
        kik_use_outer=True,
        kik_feedback_mode="residual",
        kik_window_sizes=None,
        kik_local_scale_init=0.1,
        kik_global_scale_init=0.01,
        kik_beta_init=0.1,
        ukan_residual_scale_init=0.1,
        use_kan=True,
        ukan_mixer_type=None,
        use_ubsf=None,
        use_mgpg=None,
        skip_fusion_type=None,
        gradient_prior_type=None,
        use_edge_aux=True,
        ukan_drop_rate=0.0,
        ukan_drop_path_rate=0.0,
        ukan_grid_size=5,
        ukan_grid_update_interval=0,
        ukan_grid_update_max_samples=1024,
        ukan_fast_init=True,
        mgpg_inplane=80,
        mgpg_reduce_channels=24,
        mgpg_output_channels=48,
        head_bias_init=-1.5,
        kik_inner_projection=None,
        kik_outer_projection="kan",
        ukan_spline_order=3,
        pbsf_options=None,
        detach_coarse_features=True,
        mgpg_operator_mode="full",
        guidance_options=None,
        **kwargs,
    ):
        super().__init__()
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"Unsupported LINKAN argument(s): {unknown}")

        if use_ubsf is None:
            use_ubsf = True
        if use_mgpg is None:
            use_mgpg = True
        if in_ch is not None:
            input_channels = in_ch
        if in_channels is not None:
            input_channels = in_channels
        if out_ch is not None:
            num_classes = out_ch

        self.input_channels = int(input_channels)
        self.num_classes = int(num_classes)
        self.encoder_type = str(encoder_type).lower()
        self.decoder_type = str(decoder_type).lower()
        if self.decoder_type != "legacy":
            raise ValueError(
                "Only the original legacy decoder is supported. "
                "Use the archived implementation in backups for removed decoder checkpoints."
            )
        if self.encoder_type != "legacy":
            raise ValueError(
                "This version restores the legacy window-KIK model. "
                "Nested encoder configurations and checkpoints require their original implementation."
            )
        if stage_channels is None:
            stage_channels = (64, 128, 256, 384, 512)
        self.norm_type = norm_type
        self.use_kik = bool(use_kik)
        self.kik_block_type = str(kik_block_type).strip().lower().replace("-", "_")
        if not self.use_kik:
            self.kik_block_type = "none"
        if self.kik_block_type not in {"none", "kik", "kan"}:
            raise ValueError("kik_block_type must be one of {'none', 'kik', 'kan'}.")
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
        self.kik_global_scale_init = float(kik_global_scale_init)
        self.kik_beta_init = float(kik_beta_init)
        self.ukan_residual_scale_init = float(ukan_residual_scale_init)
        if self.use_kik and not self.kik_use_inner and not self.kik_use_outer:
            raise ValueError("LINKAN requires Inner KAN and/or Outer KAN when KAN-in-KAN is enabled.")
        self.kik_positions = self._resolve_kik_positions(kik_positions)
        self.use_kan = bool(use_kan)
        if ukan_mixer_type is None:
            ukan_mixer_type = "kan" if self.use_kan else "linear"
        self.ukan_mixer_type = str(ukan_mixer_type).strip().lower().replace("-", "_")
        if gradient_prior_type is None:
            gradient_prior_type = "mgpg" if use_mgpg else "none"
        self.gradient_prior_type = str(gradient_prior_type).strip().lower().replace("-", "_")
        if self.gradient_prior_type not in {"none", "mgpg", "sobel"}:
            raise ValueError("gradient_prior_type must be one of {'none', 'mgpg', 'sobel'}.")
        self.use_mgpg = self.gradient_prior_type != "none"
        self.use_edge_aux = bool(use_edge_aux)
        if skip_fusion_type is None:
            skip_fusion_type = "pbsf" if use_ubsf else "projection"
        self.skip_fusion_type = str(skip_fusion_type).strip().lower().replace("-", "_")
        if self.skip_fusion_type == "ubsf":
            self.skip_fusion_type = "pbsf"
        if self.skip_fusion_type not in {"projection", "pbsf", "attention_gate"}:
            raise ValueError(
                "skip_fusion_type must be one of {'projection', 'pbsf', 'attention_gate'}."
            )
        self.use_pbsf = self.skip_fusion_type == "pbsf"
        self.use_ubsf = self.use_pbsf  # Historical public option alias.
        self.ukan_grid_size = int(ukan_grid_size)
        self.ukan_grid_update_interval = max(int(ukan_grid_update_interval), 0)
        self.ukan_grid_update_max_samples = max(int(ukan_grid_update_max_samples), 1)
        self.ukan_fast_init = bool(ukan_fast_init)
        self.mgpg_inplane = int(mgpg_inplane)
        self.mgpg_reduce_channels = int(mgpg_reduce_channels)
        self.mgpg_output_channels = int(mgpg_output_channels)
        self.head_bias_init = float(head_bias_init)
        self.kik_inner_projection = kik_inner_projection
        self.kik_outer_projection = kik_outer_projection
        self.ukan_spline_order = int(ukan_spline_order)
        self.pbsf_options = dict(pbsf_options or {})
        self.pbsf_fusion_type = str(self.pbsf_options.get("fusion_type", "gated")).lower()
        if self.pbsf_fusion_type != "gated":
            raise ValueError("LINKAN requires gated PBSF.")
        self.detach_coarse_features = bool(detach_coarse_features)
        if mgpg_operator_mode not in {"full", "directional", "circular", "plain"}:
            raise ValueError("Unknown MGPG operator mode.")

        self.channels = self._resolve_stage_channels(stage_channels)
        c1, c2, c3, c4, c5 = self.channels

        self.pool = nn.MaxPool2d(2, 2)
        self.encoder1 = EncoderConvBlock(self.input_channels, c1, norm_type=norm_type)
        self.encoder2 = EncoderConvBlock(c1, c2, norm_type=norm_type)
        self.encoder3 = EncoderConvBlock(c2, c3, norm_type=norm_type)
        self.enc1_semantic = self._make_kik_block("enc1", c1, drop_rate=ukan_drop_rate)
        self.enc2_semantic = self._make_kik_block("enc2", c2, drop_rate=ukan_drop_rate)
        self.enc3_semantic = self._make_kik_block("enc3", c3, drop_rate=ukan_drop_rate)
        self.down4 = ConvNormActBlock(c3, c4, kernel_size=3, stride=2, norm_type=norm_type)
        self.enc4_semantic = self._make_kik_block(
            "enc4", c4, drop_rate=ukan_drop_rate, drop_path_rate=ukan_drop_path_rate)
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

        if self.gradient_prior_type == "mgpg":
            if self.mgpg_output_channels != self.mgpg_reduce_channels * 2:
                raise ValueError(
                    "Paper LINKAN requires mgpg_output_channels == "
                    "2 * mgpg_reduce_channels."
                )
            self.gradient_prior_generator = MultiScaleGradientPriorGeneration(
                inplane=self.mgpg_inplane,
                reduce_channels=self.mgpg_reduce_channels,
            )
            if mgpg_operator_mode != "full":
                op_type = {"directional": "gd", "circular": "cygd", "plain": "plain"}[mgpg_operator_mode]
                for module in self.gradient_prior_generator.modules():
                    if isinstance(module, DirectionalGradientConv):
                        module.op_type = op_type
        elif self.gradient_prior_type == "sobel":
            self.gradient_prior_generator = FixedMultiScaleSobelPrior(
                self.input_channels, self.mgpg_output_channels
            )
        else:
            self.gradient_prior_generator = None
        self.segmentation_head = nn.Conv2d(c1, self.num_classes, kernel_size=1)
        # Keep the two supervised coarse heads independent of PBSF so that the
        # w/o PBSF ablation retains exactly the same coarse deep supervision.
        self.prediction_head5 = nn.Conv2d(c5, self.num_classes, kernel_size=1)
        self.prediction_head4 = nn.Conv2d(c4, self.num_classes, kernel_size=1)
        self.prediction_head3 = nn.Conv2d(c3, self.num_classes, kernel_size=1)

        self.apply(self._init_weights)
        self._init_heads()
        # Add guidance after shared initialization, preserving the former
        # KIK-guided model's state-dict keys and initialization order.
        guidance = dict(guidance_options or {})
        guidance_enabled = guidance.pop("enabled", True)
        if not isinstance(guidance_enabled, bool):
            raise ValueError("MGPG guidance.enabled must be boolean.")
        if guidance_enabled and isinstance(self.gradient_prior_generator, MultiScaleGradientPriorGeneration):
            self.gradient_prior_generator = KIKGuidedMGPG(
                self.gradient_prior_generator, self.channels[1:4],
                norm_type=self.norm_type, **guidance,
            )
            self.mgpg_guidance_config = dict(self.gradient_prior_generator.config)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        has_nested = any(key.startswith(prefix + "encoder.stem.") for key in state_dict)
        if has_nested:
            raise RuntimeError(
                "Nested encoder weights cannot be loaded into the restored legacy window-KIK model. "
                "Use the checkpoint's original implementation for evaluation.")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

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
        if self.skip_fusion_type == "pbsf":
            options = dict(self.pbsf_options)
            gated_options = options.pop("gated", None) or {}
            options.pop("fusion_type", None)
            if options:
                raise ValueError(f"Unknown gated PBSF options: {sorted(options)}")
            return PBSFGatedFusion(
                skip_channels, out_channels, gradient_channels, out_channels,
                norm_type=self.norm_type, use_gradient=self.gradient_prior_type != "none",
                **gated_options,
            )
        if self.skip_fusion_type == "attention_gate":
            return AttentionGateFusion(
                skip_channels, out_channels, out_channels, norm_type=self.norm_type
            )
        return SkipProjectionOnly(skip_channels, out_channels, norm_type=self.norm_type)

    def _make_kik_block(self, position, channels, drop_rate=0.0, drop_path_rate=0.0):
        if self.kik_block_type == "none" or position not in self.kik_positions:
            return nn.Identity()
        if self.kik_block_type == "kan":
            return SingleLevelKANBlock(
                channels,
                drop_rate=drop_rate,
                drop_path_rate=drop_path_rate,
                use_kan=self.use_kan,
                mixer_type=self.ukan_mixer_type,
                grid_size=self.ukan_grid_size,
                fast_kan_init=self.ukan_fast_init,
                norm_type=self.norm_type,
                grid_update_interval=self.ukan_grid_update_interval,
                grid_update_max_samples=self.ukan_grid_update_max_samples,
            )
        return KANInKANBlock(
            channels,
            window_size=self.kik_window_sizes[position],
            use_inner=self.kik_use_inner,
            use_outer=self.kik_use_outer,
            feedback_mode=self.kik_feedback_mode,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
            use_kan=self.use_kan,
            mixer_type=self.ukan_mixer_type,
            grid_size=self.ukan_grid_size,
            fast_kan_init=self.ukan_fast_init,
            norm_type=self.norm_type,
            local_scale_init=self.kik_local_scale_init,
            global_scale_init=self.kik_global_scale_init,
            beta_init=self.kik_beta_init,
            residual_scale_init=self.ukan_residual_scale_init,
            grid_update_interval=self.ukan_grid_update_interval,
            grid_update_max_samples=self.ukan_grid_update_max_samples,
            inner_projection=self.kik_inner_projection,
            outer_projection=self.kik_outer_projection,
            spline_order=self.ukan_spline_order,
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
        gate,
        gradient_feat=None,
        boundary_probability=None,
    ):
        if self.skip_fusion_type == "pbsf":
            return module(skip, gate, gradient_feat, boundary_probability)
        if self.skip_fusion_type == "attention_gate":
            return module(skip, gate)
        return module(skip)

    def _decode(self, features, mgpg_features):
        t1, t2, t3, t4, bottleneck = features
        boundary_probability = None
        if self.use_pbsf and mgpg_features is not None:
            boundary_probability = mgpg_features["edge_logits"].detach().sigmoid()
        d5 = self.dec5(bottleneck)
        d4 = self._upsample_to(self.up4_proj(d5), t4)
        coarse_prediction5 = self._resize_logits(
            self.prediction_head5(self._coarse_input(d5)), d4.shape[-2:]
        )
        s4 = self._apply_skip(
            self.skip4,
            t4,
            d4,
            mgpg_features["g4"] if mgpg_features is not None else None,
            boundary_probability=boundary_probability,
        )
        d4 = self.dec4(torch.cat([d4, s4], dim=1))
        coarse_prediction4 = self.prediction_head4(self._coarse_input(d4))

        d3 = self._upsample_to(self.up3_proj(d4), t3)
        s3 = self._apply_skip(
            self.skip3,
            t3,
            d3,
            mgpg_features["g3"] if mgpg_features is not None else None,
            boundary_probability=boundary_probability,
        )
        d3 = self.dec3(torch.cat([d3, s3], dim=1))

        d2 = self._upsample_to(self.up2_proj(d3), t2)
        s2 = self._apply_skip(
            self.skip2,
            t2,
            d2,
            mgpg_features["g2"] if mgpg_features is not None else None,
            boundary_probability=boundary_probability,
        )
        d2 = self.dec2(torch.cat([d2, s2], dim=1))

        d1 = self._upsample_to(self.up1_proj(d2), t1)
        s1 = self._apply_skip(
            self.skip1,
            t1,
            d1,
            mgpg_features["g1"] if mgpg_features is not None else None,
            boundary_probability=boundary_probability,
        )
        d1 = self.dec1(torch.cat([d1, s1], dim=1))

        d0 = F.interpolate(self.up0_proj(d1), scale_factor=2, mode="bilinear", align_corners=False)
        coarse_logits = (coarse_prediction5, coarse_prediction4)
        return d0, d1, d2, d3, d4, coarse_logits

    def _coarse_input(self, feature):
        return feature.detach() if self.detach_coarse_features else feature

    def forward(self, x):
        input_size = x.shape[-2:]
        features = self._encode(x)
        if isinstance(self.gradient_prior_generator, KIKGuidedMGPG):
            mgpg_features = self.gradient_prior_generator(x, features[1:4])
        else:
            mgpg_features = self.gradient_prior_generator(x) if self.gradient_prior_generator is not None else None
        d0, d1, d2, d3, d4, coarse_logits = self._decode(features, mgpg_features)
        logits = self._resize_logits(self.segmentation_head(d0), input_size)
        edge_logits = None
        if self.use_edge_aux and mgpg_features is not None and "edge_logits" in mgpg_features:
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

__all__ = ["LINKAN", "KIKGuidedMGPG", "PBSFGatedFusion"]
