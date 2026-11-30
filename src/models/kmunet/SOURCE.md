# KMUNet source and adaptation

- Repository: https://github.com/zhang-hongsheng/KMUNet
- Local source: `D:/pycharm-codes/GitHub/KMUNet/KMUNet/code/model/KMUNet.py`
- Commit: `e9451e7db8d0e60f115fc13f63bc4d4e640cfd6f`
- Original file SHA-256: `4f63d1abd9cc9a51adb68074dbe235b623f6971c0106453fd47375089fc5bda5`
- No license file was present in the supplied checkout.

`model.py` preserves the supplied architecture, including upstream execution
details: `_VSSLayer_up` recomputes each block from the same skip/upsampled
features, the decoder's `vssblock` is instantiated but never called, and the
encoder's final downsample is computed but its result is not returned. These
are not silently repaired or removed for this comparison.

The only edits in `model.py` capture missing scan dependencies explicitly and
remove the global monkeypatch of timm's `DropPath.__repr__`.
The wrapper in `__init__.py` sets the input/output channels, retains depths
`[1,2,6,2]`, hidden dimensions `[64,128,256,512]`, patch size 4 and KAN bridge,
and checks RGB/CUDA/spatial requirements. The original embedding hardcodes
48 input features and 64 output features, so alternate input channels and
widths are not exposed. Spatial dimensions must be multiples of 64 because
all four encoder stages execute a patch merge.

Binary segmentation uses `num_classes=1` with raw logits. The existing
`UnifiedOutputAdapter` supplies the project's output dictionary with absent
auxiliary heads set to `None`; preprocessing, splits, loss, and metrics remain
those selected by the dataset configuration. No pretrained weights are used.

The upstream README records torch 2.3.1+cu118, torchvision 0.18.1+cu118,
causal-conv1d 1.1.1 and mamba-ssm 1.1.2. These are source environment notes,
not mandatory global pins for this project. A functioning compiled
`mamba_ssm.ops.selective_scan_interface.selective_scan_fn` is required;
missing dependencies fail explicitly. There is no production reference or
replacement backend.
