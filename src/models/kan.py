import math

import torch
import torch.nn.functional as F
from torch import nn


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)


def drop_path(x, drop_prob=0.0, training=False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


def make_norm2d(channels, norm_type="group"):
    if norm_type == "batch":
        return nn.BatchNorm2d(channels)
    groups = min(8, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class KANLinear(torch.nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        grid_size=5,
        spline_order=3,
        scale_noise=0.1,
        scale_base=1.0,
        scale_spline=1.0,
        enable_standalone_scale_spline=True,
        base_activation=torch.nn.SiLU,
        grid_eps=0.02,
        grid_range=[-1, 1],
        fast_init=False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            (torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_range[0])
            .expand(in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)

        self.base_weight = torch.nn.Parameter(torch.Tensor(out_features, in_features))
        self.spline_weight = torch.nn.Parameter(
            torch.Tensor(out_features, in_features, grid_size + spline_order)
        )
        if enable_standalone_scale_spline:
            self.spline_scaler = torch.nn.Parameter(
                torch.Tensor(out_features, in_features)
            )

        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation = base_activation()
        self.grid_eps = grid_eps
        self.fast_init = bool(fast_init)

        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            if self.fast_init:
                torch.nn.init.normal_(
                    self.spline_weight,
                    mean=0.0,
                    std=self.scale_noise / max(self.grid_size, 1),
                )
                if not self.enable_standalone_scale_spline:
                    self.spline_weight.mul_(self.scale_spline)
            else:
                noise = (
                    (torch.rand(self.grid_size + 1, self.in_features, self.out_features) - 0.5)
                    * self.scale_noise
                    / self.grid_size
                )
                self.spline_weight.data.copy_(
                    (self.scale_spline if not self.enable_standalone_scale_spline else 1.0)
                    * self.curve2coeff(
                        self.grid.T[self.spline_order : -self.spline_order],
                        noise,
                    )
                )
            if self.enable_standalone_scale_spline:
                torch.nn.init.kaiming_uniform_(
                    self.spline_scaler,
                    a=math.sqrt(5) * self.scale_spline,
                )

    def b_splines(self, x: torch.Tensor):
        assert x.dim() == 2 and x.size(1) == self.in_features

        grid: torch.Tensor = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                (x - grid[:, : -(k + 1)])
                / (grid[:, k:-1] - grid[:, : -(k + 1)])
                * bases[:, :, :-1]
            ) + (
                (grid[:, k + 1 :] - x)
                / (grid[:, k + 1 :] - grid[:, 1:(-k)])
                * bases[:, :, 1:]
            )
        assert bases.size() == (
            x.size(0),
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return bases.contiguous()

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
        assert x.dim() == 2 and x.size(1) == self.in_features
        assert y.size() == (x.size(0), self.in_features, self.out_features)

        a = self.b_splines(x).transpose(0, 1)
        b = y.transpose(0, 1)
        solution = torch.linalg.lstsq(a, b).solution
        result = solution.permute(2, 0, 1)

        assert result.size() == (
            self.out_features,
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return result.contiguous()

    @property
    def scaled_spline_weight(self):
        return self.spline_weight * (
            self.spline_scaler.unsqueeze(-1)
            if self.enable_standalone_scale_spline
            else 1.0
        )

    def forward(self, x: torch.Tensor):
        assert x.dim() == 2 and x.size(1) == self.in_features

        base_output = F.linear(self.base_activation(x), self.base_weight)
        spline_output = F.linear(
            self.b_splines(x).view(x.size(0), -1),
            self.scaled_spline_weight.view(self.out_features, -1),
        )
        return base_output + spline_output

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, margin=0.01):
        assert x.dim() == 2 and x.size(1) == self.in_features
        batch = x.size(0)

        splines = self.b_splines(x).permute(1, 0, 2)
        orig_coeff = self.scaled_spline_weight.permute(1, 2, 0)
        unreduced_spline_output = torch.bmm(splines, orig_coeff).permute(1, 0, 2)

        x_sorted = torch.sort(x, dim=0)[0]
        grid_adaptive = x_sorted[
            torch.linspace(
                0, batch - 1, self.grid_size + 1, dtype=torch.int64, device=x.device
            )
        ]

        uniform_step = (x_sorted[-1] - x_sorted[0] + 2 * margin) / self.grid_size
        grid_uniform = (
            torch.arange(self.grid_size + 1, dtype=torch.float32, device=x.device)
            .unsqueeze(1)
            * uniform_step
            + x_sorted[0]
            - margin
        )

        grid = self.grid_eps * grid_uniform + (1 - self.grid_eps) * grid_adaptive
        grid = torch.concatenate(
            [
                grid[:1]
                - uniform_step
                * torch.arange(self.spline_order, 0, -1, device=x.device).unsqueeze(1),
                grid,
                grid[-1:]
                + uniform_step
                * torch.arange(1, self.spline_order + 1, device=x.device).unsqueeze(1),
            ],
            dim=0,
        )

        self.grid.copy_(grid.T)
        coeff = self.curve2coeff(x, unreduced_spline_output)
        if self.enable_standalone_scale_spline:
            scaler = self.spline_scaler.unsqueeze(-1)
            eps = torch.finfo(scaler.dtype).eps
            safe_scaler = torch.where(
                scaler.abs() > eps,
                scaler,
                torch.where(scaler >= 0, torch.full_like(scaler, eps), torch.full_like(scaler, -eps)),
            )
            coeff = coeff / safe_scaler
        self.spline_weight.data.copy_(coeff)

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        l1_fake = self.spline_weight.abs().mean(-1)
        regularization_loss_activation = l1_fake.sum()
        p = l1_fake / regularization_loss_activation
        regularization_loss_entropy = -torch.sum(p * p.log())
        return (
            regularize_activation * regularization_loss_activation
            + regularize_entropy * regularization_loss_entropy
        )


class KAN(torch.nn.Module):
    def __init__(
        self,
        layers_hidden,
        grid_size=5,
        spline_order=3,
        scale_noise=0.1,
        scale_base=1.0,
        scale_spline=1.0,
        base_activation=torch.nn.SiLU,
        grid_eps=0.02,
        grid_range=[-1, 1],
    ):
        super().__init__()
        self.grid_size = grid_size
        self.spline_order = spline_order

        self.layers = torch.nn.ModuleList()
        for in_features, out_features in zip(layers_hidden, layers_hidden[1:]):
            self.layers.append(
                KANLinear(
                    in_features,
                    out_features,
                    grid_size=grid_size,
                    spline_order=spline_order,
                    scale_noise=scale_noise,
                    scale_base=scale_base,
                    scale_spline=scale_spline,
                    base_activation=base_activation,
                    grid_eps=grid_eps,
                    grid_range=grid_range,
                )
            )

    def forward(self, x: torch.Tensor, update_grid=False):
        for layer in self.layers:
            if update_grid:
                layer.update_grid(x)
            x = layer(x)
        return x

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        return sum(
            layer.regularization_loss(regularize_activation, regularize_entropy)
            for layer in self.layers
        )


class ParameterMatchedMLP(nn.Module):
    """Two-layer MLP with approximately the same weights as one KANLinear.

    A KANLinear with standalone spline scaling contains
    ``Cin*Cout*(grid_size+spline_order+2)`` trainable weights.  This control
    chooses its hidden width so the two bias-free linear layers have the same
    parameter budget, preventing a KAN-vs-MLP ablation from being confounded by
    model capacity.
    """

    def __init__(self, in_features, out_features, grid_size=5, spline_order=3):
        super().__init__()
        in_features = int(in_features)
        out_features = int(out_features)
        target_parameters = in_features * out_features * (int(grid_size) + int(spline_order) + 2)
        hidden_features = max(1, round(target_parameters / max(in_features + out_features, 1)))
        self.in_features = in_features
        self.out_features = out_features
        self.hidden_features = hidden_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=False)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=False)

    def forward(self, x):
        return self.fc2(self.activation(self.fc1(x)))


def replace_kan_projections(module, projection="kan", spline_order=3):
    """Configure KIK projections without depending on deleted study tooling."""
    projection = str(projection).lower().replace("-", "_")
    projection = {"mlp": "matched_mlp", "parameter_matched_mlp": "matched_mlp",
                  "dense": "linear"}.get(projection, projection)
    if projection not in {"kan", "linear", "matched_mlp"}:
        raise ValueError(f"Unsupported KIK projection: {projection}")
    for name, child in list(module.named_children()):
        if not isinstance(child, KANLinear):
            replace_kan_projections(child, projection, spline_order)
            continue
        if projection == "kan" and child.spline_order == int(spline_order):
            continue
        if projection == "linear":
            replacement = nn.Linear(child.in_features, child.out_features)
        elif projection == "matched_mlp":
            replacement = ParameterMatchedMLP(child.in_features, child.out_features,
                                              child.grid_size, spline_order)
        else:
            replacement = KANLinear(child.in_features, child.out_features,
                                    grid_size=child.grid_size, spline_order=int(spline_order),
                                    fast_init=child.fast_init)
        setattr(module, name, replacement.to(device=child.base_weight.device, dtype=child.base_weight.dtype))


class DepthwiseConvNormAct(nn.Module):
    def __init__(self, dim=768, norm_type="batch"):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)
        self.bn = make_norm2d(dim, norm_type)
        self.relu = nn.ReLU()

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).reshape(B, C, H, W)
        x = self.dwconv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class KANLayer(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.,
        no_kan=False,
        grid_size=5,
        fast_kan_init=False,
        mixer_type=None,
        norm_type="group",
        grid_update_interval=0,
        grid_update_max_samples=1024,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.dim = in_features

        grid_size = int(grid_size)
        spline_order = 3
        scale_noise = 0.1
        scale_base = 1.0
        scale_spline = 1.0
        base_activation = torch.nn.SiLU
        grid_eps = 0.02
        grid_range = [-1, 1]

        if mixer_type is None:
            mixer_type = "linear" if bool(no_kan) else "kan"
        mixer_type = str(mixer_type).strip().lower().replace("-", "_")
        aliases = {"mlp": "matched_mlp", "parameter_matched_mlp": "matched_mlp", "dense": "linear"}
        self.mixer_type = aliases.get(mixer_type, mixer_type)
        if self.mixer_type not in {"kan", "matched_mlp", "linear"}:
            raise ValueError("mixer_type must be one of {'kan', 'matched_mlp', 'linear'}.")
        self.grid_update_interval = max(int(grid_update_interval), 0)
        self.grid_update_max_samples = max(int(grid_update_max_samples), 1)
        self.register_buffer("_grid_forward_count", torch.zeros((), dtype=torch.long), persistent=False)

        def make_projection(input_dim, output_dim):
            if self.mixer_type == "kan":
                return KANLinear(
                    input_dim,
                    output_dim,
                    grid_size=grid_size,
                    spline_order=spline_order,
                    scale_noise=scale_noise,
                    scale_base=scale_base,
                    scale_spline=scale_spline,
                    base_activation=base_activation,
                    grid_eps=grid_eps,
                    grid_range=grid_range,
                    fast_init=fast_kan_init,
                )
            if self.mixer_type == "matched_mlp":
                return ParameterMatchedMLP(
                    input_dim,
                    output_dim,
                    grid_size=grid_size,
                    spline_order=spline_order,
                )
            return nn.Linear(input_dim, output_dim)

        self.fc1 = make_projection(in_features, hidden_features)
        self.fc2 = make_projection(hidden_features, out_features)
        self.fc3 = make_projection(hidden_features, out_features)

        self.dwconv_1 = DepthwiseConvNormAct(hidden_features, norm_type=norm_type)
        self.dwconv_2 = DepthwiseConvNormAct(hidden_features, norm_type=norm_type)
        self.dwconv_3 = DepthwiseConvNormAct(hidden_features, norm_type=norm_type)
        self.drop = nn.Dropout(drop)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def _maybe_update_grid(self, projection, x, should_update):
        if not should_update or not isinstance(projection, KANLinear):
            return
        samples = x.detach().reshape(-1, x.shape[-1]).float()
        if samples.shape[0] > self.grid_update_max_samples:
            indices = torch.linspace(
                0,
                samples.shape[0] - 1,
                self.grid_update_max_samples,
                device=samples.device,
            ).long()
            samples = samples.index_select(0, indices)
        projection.update_grid(samples)

    def forward(self, x, H, W):
        B, N, C = x.shape
        next_forward_count = int(self._grid_forward_count.item()) + 1
        should_update = (
            self.training
            and self.mixer_type == "kan"
            and self.grid_update_interval > 0
            and next_forward_count % self.grid_update_interval == 0
        )

        self._maybe_update_grid(self.fc1, x, should_update)
        x = self.fc1(x.reshape(B * N, C))
        x = x.reshape(B, N, C).contiguous()
        x = self.dwconv_1(x, H, W)
        self._maybe_update_grid(self.fc2, x, should_update)
        x = self.fc2(x.reshape(B * N, C))
        x = x.reshape(B, N, C).contiguous()
        x = self.dwconv_2(x, H, W)
        self._maybe_update_grid(self.fc3, x, should_update)
        x = self.fc3(x.reshape(B * N, C))
        x = x.reshape(B, N, C).contiguous()
        x = self.dwconv_3(x, H, W)

        x = self.drop(x)
        if self.training:
            self._grid_forward_count.add_(1)
        return x


class KANBlock(nn.Module):
    def __init__(
        self,
        dim,
        drop=0.,
        drop_path=0.,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        no_kan=False,
        grid_size=5,
        fast_kan_init=False,
        mixer_type=None,
        norm_type="group",
        grid_update_interval=0,
        grid_update_max_samples=1024,
    ):
        super().__init__()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim)
        self.layer = KANLayer(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
            no_kan=no_kan,
            grid_size=grid_size,
            fast_kan_init=fast_kan_init,
            mixer_type=mixer_type,
            norm_type=norm_type,
            grid_update_interval=grid_update_interval,
            grid_update_max_samples=grid_update_max_samples,
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        x = x + self.drop_path(self.layer(self.norm2(x), H, W))
        return x


class EncoderConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, norm_type="group"):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            make_norm2d(out_ch, norm_type),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            make_norm2d(out_ch, norm_type),
            nn.ReLU(inplace=False),
        )

    def forward(self, input):
        return self.conv(input)


class DecoderConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, norm_type="group"):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            make_norm2d(out_ch, norm_type),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            make_norm2d(out_ch, norm_type),
            nn.ReLU(inplace=False),
        )

    def forward(self, input):
        return self.conv(input)


__all__ = [
    "DecoderConvBlock",
    "EncoderConvBlock",
    "KAN",
    "KANBlock",
    "KANLayer",
    "KANLinear",
    "ParameterMatchedMLP",
]
