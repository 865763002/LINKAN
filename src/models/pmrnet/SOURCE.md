# PMRNet source and adapter

- Supplied source: `D:/pycharm-codes/GitHub/PMRNet/PMRNet.py`.
- Repository: https://github.com/KangBoce/PMRNet
- Commit: `5be809cd0df183ff4f139119b2aedc6742815aeb`.
- `network.py` is copied byte-for-byte. Source SHA-256 and all network
  class/function AST hashes are recorded in `source_manifest.json`.
- This checkout contains one network file; no training recipe, pretrained
  checkpoint, paper metadata or standalone LICENSE file was supplied.

All original components, including ESConv, AS, RGDS, LMB, PR, PGRF and BF, retain
their supplied implementations and initialization. Channels remain [24,48,96,192].
The wrapper uses the original `in_channels` and `num_classes` constructor
arguments to select RGB and a single foreground logit, replacing the constructor's
default two-class output. It adds only comparison metadata.

Training, preprocessing, loss, threshold and metrics use the LINKAN framework.
This is an adaptation of the supplied network, not a reconstruction of an
unavailable original PMRNet training recipe. No pretrained weights are used.
Training commands are provided in the root `README.md`.
