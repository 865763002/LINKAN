# Local integration validation (2026-10-30)

Environment: Windows, Python 3.12, PyTorch 2.4.1+cu124; CUDA available;
`mamba_ssm` and `selective_scan_cuda` absent.

Passed:

- Factory registration, aliases and inclusion in `--models all`.
- All five dataset configurations retain RGB / single-channel binary output
  and spatial sizes compatible with KMUNet.
- Missing scan dependencies and non-RGB construction fail explicitly.
- `python -E -m tests.test_kmunet --reference-diagnostic`: full default
  network on a synthetic 1x3x64x64 CUDA tensor, using only the test script's
  mathematical reference scan. Unified outputs, finite loss and gradients,
  an AdamW parameter update and evaluation passed. Parameters: 55,033,911.
  This includes unused modules present in the supplied source.
- GlaS local data check with `--data-only --sample-only`: 68 training and 17
  test pairs; pairing names checked, first image/mask per split decoded and
  transformed. Remaining files were not decoded by this check.
- Five-dataset / three-seed training dry run generated 15 distinct jobs with
  `--model-name kmunet` and seed-specific run directories.

Not validated: official compiled selective-scan forward/backward, full-size
256x256 runtime/memory, server data, checkpoint training/test pipeline, or
formal segmentation performance. No formal training was launched.

Server validation before training:

```bash
python scripts/check_runtime.py --configs glas --models kmunet --batch-size 1 --device cuda:0
```

The test-only reference scan cannot be selected through production config or
the factory. To rerun lightweight integration checks without the diagnostic:
`python -E -m tests.test_kmunet`.
