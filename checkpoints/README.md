# Trained inference model

The uncompressed `linkan_cvc_demo.pth` file is distributed as the `review-demo-v1` GitHub release asset. Run `python scripts/download_model.py` after cloning. SHA-256 and byte size are recorded in `linkan_cvc_demo.json`. An anonymous mirror must provide an accessible attachment; its URL can be passed with `--url`. Private GitHub access can use a user-supplied `GITHUB_TOKEN` environment variable; no credentials are shipped.

Full LINKAN, CVC, seed42, 100 training epochs, best epoch97. This is the approved functional demo model, not the 500-epoch manuscript model. Training optimizer state, local paths and author identifiers were stripped.

The payload contains format `linkan-review-v1`, `state_dict`, saved `config` and anonymous `provenance`. Load with `weights_only=True`; `infer.py` requires strict state compatibility. Training and released model-source hashes differ and are recorded. Successful weight loading establishes compatibility, not historical training equivalence.
