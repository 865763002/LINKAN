# MedVKAN local integration validation (2026-11-04)

Environment: Windows, Python 3.12, PyTorch 2.4.1+cu124, RTX4060 Laptop GPU.
The local environment does not contain `mamba_ssm` or its official CUDA scan.

Passed:

- Original network class AST equality against the supplied source.
- Factory registration, `medvkan`/`med_vkan` naming, paper/all presets, and
  compatibility with all five RGB / binary / 256x256 dataset configurations.
- Explicit failure when the official scan is unavailable; no fallback.
- `python -E -m tests.test_medvkan --reference-diagnostic`: full default
  network on synthetic 2x3x64x64 CUDA tensors, using a test-only mathematical
  grouped selective-scan recurrence. Unified outputs, finite loss and
  gradients, an AdamW parameter update, and evaluation passed.
  Parameters: 51,874,330; diagnostic loss: approximately 0.7846154.
- The reference recurrence lives only in the test module, and cannot be
  selected by the production model/configuration.
- GlaS local data-only check: 68 training and 17 test pairs; pair names and
  the first decoded/transformed sample per split passed. This does not
  validate all images or server data.
- Updated paper dry run generated 260 jobs, including 10 `medvkan` jobs,
  with 100 epochs, batch4, seeds42/43 and the new output root.

These are engineering checks, not formal segmentation results. The diagnostic
does not validate the real scan backend, full-size 256x256 batch4 memory or
speed, server data or 100-epoch training. No formal training was launched.

Before training on the server:

```bash
python scripts/check_runtime.py --configs glas --models medvkan --batch-size 4 --device cuda:0
python scripts/run_experiments.py train --configs busi glas cvc brisc isic --models paper --devices cuda:0 cuda:1 --num-workers 4 --continue-on-error --dry-run
```

Check all methods and actual datasets before removing `--dry-run`.
The 26-method / 260-job check above records the earlier v2 preset. The current
paper preset is the subsequently selected 20-method / 200-job v3 batch; see
the project README for the current list. Results write to
`outputs`, with a distinct experiment prefix. MedVKAN has no
production timing measurement yet.
