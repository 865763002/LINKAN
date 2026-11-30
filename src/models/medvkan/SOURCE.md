# MedVKAN source and comparison adapter

- Repository: https://github.com/beginner-cjh/MedVKAN
- Supplied checkout: `D:/pycharm-codes/GitHub/MedVKAN`
- Checkout base commit: `189c35950157dd45efe7d870148c838f38cc771c`
- Network source: `medvkan/nnunetv2/nets/MedVKAN.py`
- Original network SHA-256: `f4e5b1f5ce218c40085dbd84b54c0934481094dd6c54cc99b7a07fcd7c2b3c20`
- License: Apache-2.0; original LICENSE is included.
- Exact file hashes and network-class AST hash: `source_manifest.json`.

The supplied README identifies **MedVKAN: Efficient Feature Extraction with
Mamba and KAN for Medical Image Segmentation**, authors Hancan Zhu, Jinhao
Chen and Guanghua He, with a 2026 citation. This is different from Yang et
al.'s MedKAN classification method. Correct the comparison table's method
name and citation accordingly; `medkan` is deliberately not an alias.

All network class definitions in `model.py` retain the upstream AST,
including its attention, KAN, EFConv, scan routes, encoder and decoder.
The adapter removes unused nnU-Net/MONAI imports, the nnU-Net plans factory,
and a global timm DropPath repr monkeypatch. It captures an unavailable
Mamba import so construction raises an actionable error. The original
He initializer is copied separately; the dynamic-network-architectures
initializer is still applied, in the original order.

The wrapper instantiates the same factory defaults: features
`[24,48,96,192,384,768]`, encoder and decoder depths `[4,4]`, drop rate,
attention drop rate and drop-path rate `0.3`, and patch-embedding input
width 192. RGB is handled by the original `num_input_channels` argument.
Inputs must be NCHW CUDA tensors with spatial dimensions divisible by 32.
No pretrained weights are loaded and no substitute scan can be selected
through the production factory or configuration.

Comparison adaptations are explicit: one raw output logit per pixel for
binary BCE-Dice, deep supervision disabled, and the project's shared data,
augmentation, optimizer, scheduler, losses and evaluation. This is a
comparison under the shared 100-epoch / seed42/43 protocol, not a reproduction
of the original nnU-Net training protocol or its reported accuracy.
The original auxiliary output layers remain instantiated.

The supplied README lists Python 3.10, torch 2.0.1, causal-conv1d 1.1.1 and
mamba-ssm 2.2.2. These are source environment notes, not global pins for this
repository. A compatible real selective-scan CUDA extension is required;
`dynamic-network-architectures` is included in the shared requirements.

Validation scope and server commands are recorded in `VALIDATION.md`.
