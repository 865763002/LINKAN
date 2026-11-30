# Experiments

Run commands from the repository root. The dataset YAML files inherit shared
settings from [configs/common.yaml](../configs/common.yaml).

## Ablations and sensitivity

```bash
python scripts/run_ablation.py plan
python scripts/run_ablation.py check --devices cuda:0
python scripts/run_ablation.py train --devices cuda:0 --continue-on-error
python scripts/run_ablation.py summarize
```

Use `--suite sensitivity` to select the KIK window, segmentation loss mix,
auxiliary weight, and boundary weight sweeps. The same variant definitions are
available for an individual run.

```bash
python main.py --mode train --config glas --ablation no_pbsf --device cuda:0
```

## Comparisons

Preview the comparison preset before scheduling jobs.

```bash
python scripts/run_experiments.py train --configs busi glas cvc brisc isic --models paper --devices cuda:0 cuda:1 --dry-run
python scripts/summarize_experiments.py --models paper
```

Some models require CUDA extensions or additional pretrained assets. Check each
selected model with `scripts/check_runtime.py` and review its source notes under
[the model package](../src/models/). Keep training budgets, dataset splits, and
seed counts consistent when reporting results from multiple methods.

## External evaluation

Prepare Kvasir-SEG and ETIS, then evaluate a trained CVC-ClinicDB checkpoint.

```bash
python scripts/prepare_generalization_data.py
python scripts/evaluate_generalization.py --device cuda:0 --checkpoints outputs/linkan/cvc/cvc_seed42/linkan_best.pth
```

The [evaluation plan](../configs/generalization_cvc_server.json) defines separate
100- and 500-epoch groups. Use `--checkpoint-roots` to provide their locations.

## Resume and migrate checkpoints

Use the same dataset, model, seed, and run name when resuming a run. Strict
resumption checks the saved source manifest. For checkpoints produced before the
package reorganization, `--resume-source-policy checkpoint` records the source
change and requires compatible model, data, and optimizer/scheduler state.
