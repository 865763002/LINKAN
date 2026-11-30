# Validation scope

Local checks used PyTorch 2.4.1+cu124 on Windows. The installed environment
does not contain mamba_ssm or selective_scan_cuda, so **real CUDA scan and
formal training remain unverified**.

- `python -m unittest tests.test_segmamba tests.test_glas_ablation -v`:
  14 passed, 1 explicitly skipped (real CUDA scan/default 256x256 model).
- `python -m unittest tests.test_kik_guided_mgpg -v`: 9 passed.
- Registry/aliases, five dataset configurations, missing-dependency and input
  guards, three-route permutations, 2D geometry, unified outputs, strict state
  loading and reduced reference-scan backward/optimizer checks passed.
- A separate test-only numerical comparison loaded the supplied original
  `Mamba` class, copied its v3 parameters strictly, and compared its forward
  against this adapter using the same CPU reference recurrence. Maximum
  differences: output 7.45e-9, input gradient 3.73e-9, parameter gradients
  1.49e-8. This validates the unfused algebra/permutations; it does not validate
  installed CUDA kernels, runtime memory, throughput or segmentation quality.
- Three-seed command generation passed with `scripts/run_experiments.py train
  --configs glas --models segmamba --seeds 42 43 44 --experiment-name segmamba2d
  --epochs 500 --device cuda:0 --dry-run`.

The reference recurrence exists only in `tests/test_segmamba.py`; production
construction fails explicitly when the real selective scan is unavailable.
No test monkeypatch or reference backend is persisted into model selection.

On the Linux/CUDA training server, with compatible compiled Mamba installed:

```bash
python -m unittest tests.test_segmamba -v
python scripts/check_runtime.py --configs glas --models segmamba --device cuda:0 --sample-only --batch-size 1
```

The first command should execute, rather than skip, the real CUDA test. Check
the intended training batch separately before starting formal comparisons.
Full benchmark reporting should call this method **SegMamba (2D adaptation)**.
