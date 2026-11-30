# ASyMnet source and adapter

- Supplied source: `D:/pycharm-codes/GitHub/ASyMnet/network/asymnet.py`.
- Repository: https://github.com/XWei98/ASyMnet
- Commit: `0077b9d9b5c5707d22f00e35cdb5f48f038120a3`.
- Exact file hashes and original class/function AST hashes are recorded in
  `source_manifest.json`. All source class and function definitions are preserved.
- No standalone LICENSE file was supplied; none is invented here.

Outside the network definitions, the adaptation removes the global monkeypatch
of `timm.DropPath.__repr__` and initializes a missing `selective_scan_fn` to None,
so the wrapper can raise an actionable dependency error. Production requires the
actual `mamba_ssm.ops.selective_scan_interface.selective_scan_fn` CUDA implementation;
it never selects a reference scan, different architecture or reduced dimensions.

The original VSSM encoder/decoder depths [2,2,9,2]/[2,9,2,2], widths [96,192,384,768],
state size 16, AESM, LSSM and cross-scale fusion remain unchanged. The source's
hard-coded skip grids [112,56,28,14] imply 448x448 input. The wrapper resizes the
shared project image to that size and restores the output logits to the shared
evaluation grid. The original eight additional outputs are scan diagnostics,
not auxiliary segmentation logits, and are not passed to the segmentation loss.
Only the original `num_classes` argument changes the default 24-class head to one.

Source limitation: `LSSM.forward` computes `W1 = int(W * self.split_ratio)` and
uses integer slicing. This split-index path does not carry gradients to
`split_ratio`. That behavior is retained and explicitly not claimed to have been
repaired or independently verified as a learned split mechanism. The supplied
README mentions training scripts that are absent from this checkout, so only
the available network can be adapted; its complete original training recipe is
not reproduced.

Current Windows environment has no Mamba extension. Import/registration, source
integrity and explicit missing-dependency behavior are verified, but actual
forward/backward, memory and checkpoint checks require the server CUDA environment.
Training commands are provided in the root `README.md`.
