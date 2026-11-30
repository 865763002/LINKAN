# CSWinUNETR source and adapter

- Supplied source: `D:/pycharm-codes/GitHub/CSWinUNETR`.
- Repository: https://github.com/labhai/CSWinUNETR
- Commit: `d23a5618d9a924a041c20dace5db394032521e02`.
- Sources: `cswinunetr/models/cswinunetr.py`, `attention.py`, `sdsconv.py`.
- These three network files are copied byte-for-byte. Original/adapted SHA-256 and
  class/function AST hashes are recorded in `source_manifest.json`.
- No standalone LICENSE file was supplied in this checkout; no license is invented here.

The adapter uses the official RGB 2D API, feature size 48, depths [2,2,2,2],
heads [2,4,8,16], original shifted cross-stripe/multiscale attention and first-stage
SDSConv with kernel sizes [11,9,7,5]. All original parameters and the native
background/foreground head remain instantiated. Binary logits are foreground
minus background; their sigmoid exactly equals the native foreground softmax.
Input dimensions must be multiples of 32 and at least 64; project inputs are 256.
The FFHQ demonstration's extra texture input and dataset-specific training code
are not used. This is a shared-protocol RGB 2D comparison, not FFHQ reproduction.

The source environment is torch 2.5.1 and MONAI 1.3.2. Local checks passed using
torch 2.4.1+cu124 and MONAI 1.5.2 without modifying this model's implementation.
Training and metrics use the LINKAN framework; no pretrained weights are required.
Training commands are provided in the root `README.md`.
