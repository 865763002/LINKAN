# Copyright (c) 2023, Tri Dao, Albert Gu.
# Adapted from SegMamba's custom Mamba-v3; see SOURCE.md and LICENSE.
import math

import torch
import torch.nn.functional as F
from torch import nn
from einops import repeat

_SCAN_IMPORT_ERROR = None
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except (ImportError, OSError) as exc:
    selective_scan_fn = None
    _SCAN_IMPORT_ERROR = exc


def require_scan_backend():
    if selective_scan_fn is None:
        raise ImportError(
            "SegMamba (2D adaptation) requires mamba_ssm.ops.selective_scan_interface."
            "selective_scan_fn and its compiled selective_scan_cuda extension. "
            "Install a compatible Mamba/CUDA build on the training server. "
            "No MLP, unidirectional Mamba or reference scan replaces the production backend."
        ) from _SCAN_IMPORT_ERROR
    return selective_scan_fn


class TriOrientatedMamba(nn.Module):
    """Original v3 parameters and three routes, using an unfused CUDA scan.

    The official fused mamba_inner_fn_no_out_proj is expanded into PyTorch
    causal convolution / projections and the real selective_scan_fn. This
    avoids requiring SegMamba's fork to replace the global mamba_ssm package.
    """
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        conv_bias=True,
        bias=False,
        use_fast_path=True,  # Fused kernel options
        layer_idx=None,
        device=None,
        dtype=None,
        bimamba_type="none",
        nslices=5
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        require_scan_backend()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.use_fast_path = use_fast_path
        self.layer_idx = layer_idx
        self.bimamba_type = bimamba_type
        self.nslices = nslices

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)

        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            **factory_kwargs,
        )

        self.activation = "silu"
        self.act = nn.SiLU()

        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = self.dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(self.d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        self.dt_proj.bias._no_reinit = True

        # S4D real initialization
        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True

        # D "skip" parameter
        self.D = nn.Parameter(torch.ones(self.d_inner, device=device))  # Keep in fp32
        self.D._no_weight_decay = True

        # bidirectional
        assert bimamba_type == "v3"

        A_b = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        A_b_log = torch.log(A_b)  # Keep A_b_log in fp32
        self.A_b_log = nn.Parameter(A_b_log)
        self.A_b_log._no_weight_decay = True 

        self.conv1d_b = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            **factory_kwargs,
        )

        self.x_proj_b = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj_b = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)

        self.D_b = nn.Parameter(torch.ones(self.d_inner, device=device))  # Keep in fp32
        self.D_b._no_weight_decay = True

        # assert bimamba_type == "v3"
        # spatial
        A_s = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        A_s_log = torch.log(A_s)  # Keep A_b_log in fp32
        self.A_s_log = nn.Parameter(A_s_log)
        self.A_s_log._no_weight_decay = True 

        self.conv1d_s = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            **factory_kwargs,
        )

        self.x_proj_s = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj_s = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)

        self.D_s = nn.Parameter(torch.ones(self.d_inner, device=device))  # Keep in fp32
        self.D_s._no_weight_decay = True




        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

    def _scan_branch(self, xz, conv, x_projection, dt_projection, A_log, D):
        x, z = xz.chunk(2, dim=1)
        length = x.shape[-1]
        x = F.silu(F.conv1d(
            x, conv.weight, conv.bias, padding=self.d_conv - 1,
            groups=self.d_inner,
        )[..., :length])
        projected = F.linear(x.transpose(1, 2), x_projection.weight)
        dt, B, C = torch.split(projected, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.linear(dt, dt_projection.weight).transpose(1, 2).contiguous()
        return require_scan_backend()(
            x.contiguous(), delta, -A_log.float().exp(),
            B.transpose(1, 2).contiguous(), C.transpose(1, 2).contiguous(), D.float(),
            z=z.contiguous(), delta_bias=dt_projection.bias.float(), delta_softplus=True,
        )

    def forward(self, hidden_states, *, nslices=None):
        batch, length, channels = hidden_states.shape
        slices = self.nslices if nslices is None else nslices
        if not isinstance(slices, int) or slices < 1 or length % slices:
            raise ValueError("SegMamba spatial scan requires length divisible by nslices.")
        if channels != self.d_model:
            raise ValueError("SegMamba token channels must match d_model.")
        xz = self.in_proj(hidden_states).transpose(1, 2).contiguous()
        forward = self._scan_branch(xz, self.conv1d, self.x_proj, self.dt_proj, self.A_log, self.D)
        backward = self._scan_branch(xz.flip(-1), self.conv1d_b, self.x_proj_b,
                                     self.dt_proj_b, self.A_b_log, self.D_b).flip(-1)
        # Same chunk/stack permutation as the official v3. On a 2D HxW grid,
        # setting nslices=H converts row-major tokens into column-major tokens.
        spatial = xz.reshape(batch, 2 * self.d_inner, slices, length // slices)
        spatial = spatial.transpose(-1, -2).flatten(-2).contiguous()
        spatial = self._scan_branch(spatial, self.conv1d_s, self.x_proj_s,
                                    self.dt_proj_s, self.A_s_log, self.D_s)
        spatial = spatial.reshape(batch, self.d_inner, length // slices, slices)
        spatial = spatial.transpose(-1, -2).flatten(-2)
        return self.out_proj((forward + backward + spatial).transpose(1, 2))
