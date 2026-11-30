# SegMamba 2D comparison adapter

- Supplied repository: `D:/pycharm-codes/GitHub/SegMamba`
- Official repository: https://github.com/ge-xing/SegMamba
- Commit read from the supplied checkout: `cff35970e0c542ad940b5701267f1ac888298b06`
- Network source: `model_segmamba/segmamba.py`
- Network source SHA-256: `03b75054c85e759b49a5fe3cc24780237ccb91f0240d197e2a2f11cfc0c4eda2`
- Mamba source: `mamba/mamba_ssm/modules/mamba_simple.py`
- Mamba source SHA-256: `e8a0b37fb4629fe704a9b9e9b7c41c0ddd674739fb2f796bd390cdc3434b8757`

The source network is a **3D** segmentation model. This comparison is explicitly
a **2D adaptation**, not a reproduction of the original 3D benchmark results.
The copied network retains the GSC blocks, eight Mamba layers (depths 2/2/2/2),
48/96/192/384 encoder channels, 768 hidden channels, MONAI residual blocks and
four UNETR upsampling stages. MONAI blocks use spatial_dims=2; explicit Conv3d,
InstanceNorm3d and channel-first LayerNorm broadcasting become their 2D forms.
The output block uses feat_size[0] instead of a hard-coded 48; the default
architecture is unchanged by this correction.

The three independent state-space parameter sets, original v3 initialization,
forward/reverse routes, spatial permutation, summation and output projection
are retained. The spatial route uses the current feature height as nslices:
the original chunk/stack permutation becomes a row-to-column traversal on a
2D feature grid. This replaces the 3D source's fixed 64/32/16/8 slice counts;
no synthetic depth axis or duplicated images are introduced.

The source requires a modified global mamba_ssm.Mamba(bimamba_type="v3").
Here its fused mamba_inner_fn_no_out_proj calls are expanded into causal
depthwise Conv1d, SiLU, input-dependent B/C/delta projections, and the **real**
mamba_ssm.ops.selective_scan_interface.selective_scan_fn CUDA operator.
This preserves the three-route SSM computation without replacing the installed
Mamba package or requiring its nonstandard constructor arguments. It is an
unfused implementation; speed/memory can differ from the original fused fork.
No CPU/reference/MLP/unidirectional replacement is selected in production.

The package is self-contained apart from the project's MONAI, PyTorch, einops
and a compatible compiled Mamba installation; the external checkout is not
needed after deployment. No pretrained weights are loaded. RGB input, binary
raw logits, dataset splits, preprocessing and losses follow the shared LINKAN
configuration. Inputs must have spatial dimensions divisible by 16, at least
32; there is no hidden resizing. UnifiedOutputAdapter supplies absent auxiliary
outputs as None. Logs/checkpoints record the explicit 2D comparison contract.

The network source retains its MONAI Apache-2.0 header. The original Mamba
copyright is retained and its Apache-2.0 LICENSE is included in this directory.
