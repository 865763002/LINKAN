# KAN-AINet source and adapter

- Supplied source: `D:/pycharm-codes/GitHub/kanainet`.
- Repository: https://github.com/biodatlab/kanainet
- Commit: `e7fe2e3f63ec1d15305f3522a48e28b59854c400`.
- Source files: `models/kan_acnet.py`, `kan_modules.py`, `kan_layers.py`.
- Network files and Apache-2.0 LICENSE are copied byte-for-byte. Exact hashes and
  all source class/function AST hashes are in `source_manifest.json`.

The supplied repository calls the method KAN-AINet in its README and retains
`KANACNet` as the implementation class. We use its training `config.py` defaults:
ConvNeXt-Tiny, base decoder channels 64, all four encoder KAN-IMM blocks, all four
decoder KAN-BAM blocks and all texture/fusion pathways. This differs from the
network constructor's ResNet34 default. The original KAN basis implementation is
preserved; it is not replaced by LINKAN's KAN layers.

The wrapper constructs on CPU with automatic upstream downloads disabled, then
strictly loads every encoder feature parameter from the official torchvision
ImageNet ConvNeXt-Tiny asset. Feature-stage mappings follow the original
constructor exactly. No learned encoder parameters are silently skipped.

- URL: https://download.pytorch.org/models/convnext_tiny-983f1562.pth
- Bytes: 114,419,221.
- SHA-256: `983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d`.

The original constructor's automatic GPU selection and eval mode are overridden
by the wrapper's CPU initialization and normal `train()`/`.to(device)` lifecycle.
The default comparison requires this asset; an explicit `kanainet.pretrained=false`
configuration is recorded as a different initialization protocol.

The upstream training loop selects `outputs[0]` and does not train with the
returned deep-supervision list. This wrapper likewise uses the main logits while
retaining the original auxiliary head parameters. It returns one foreground logit
at the input resolution. Inputs and normalization use LINKAN's shared data pipeline.
The original 512 input, differential backbone learning rate, threshold search and
Dice/Focal recipe are not used in this shared-protocol comparison. Pretraining
must be identified in comparison tables; this is not an unchanged paper reproduction.
Training commands are provided in the root `README.md`.
