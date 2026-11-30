"""Collect per-checkpoint reports; keep best and last results in separate rows."""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.utils.experiment import DEFAULT_OUTPUT_ROOT
FIELDS = ("model", "encoder", "dataset", "run", "checkpoint", "seed", "dice", "iou", "hd95",
          "params_m", "flops_g", "time_ms", "test_samples", "path")


def parse_result_file(path):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition(":")
        if separator:
            result[key.strip()] = value.strip()
    return result


def collect_results(root, checkpoint_types):
    rows = []
    for checkpoint_type in checkpoint_types:
        for path in sorted(root.glob(f"*/*/*/test_results_{checkpoint_type}.txt")):
            model, dataset, run, _ = path.relative_to(root).parts
            values = parse_result_file(path)
            config_path = path.parent / "run_config.json"
            config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
            row = {key: values.get(key, "") for key in FIELDS}
            row.update(model=model, encoder=config.get("linkan_encoder_type", ""),
                       dataset=dataset, run=run, checkpoint=checkpoint_type,
                       seed=config.get("seed", ""), path=str(path))
            rows.append(row)
    return rows


def collect_seed_summary(root, configs, models, seeds, experiment_name, expected_epochs=None, *, allow_single_run=False):
    """Aggregate independent best checkpoints, rejecting incomplete/mixed protocols."""
    from configs import load_dataset_config
    from src.utils.metrics import METRIC_VERSION

    n_runs = len(seeds)
    min_runs = 1 if allow_single_run else 2
    if not min_runs <= n_runs <= 3 or len(set(seeds)) != n_runs:
        raise ValueError(f"Expected {min_runs} to 3 distinct training seeds")
    if expected_epochs is not None and expected_epochs < 1:
        raise ValueError("Expected epochs must be positive")
    std_ddof = 1 if n_runs > 1 else None
    summaries, runs = [], []
    dataset_contracts = {}
    source_hash = None
    seen_groups = set()
    for config in configs:
        for model in models:
            full = load_dataset_config(config, PROJECT_ROOT, model)
            model, dataset = full["train"]["model_name"], full["name"]
            if (model, dataset) in seen_groups:
                raise ValueError(f"Duplicate model/dataset group: {model}/{dataset}")
            seen_groups.add((model, dataset))
            reports = []
            for seed in seeds:
                path = root / model / dataset / f"{experiment_name}_seed{seed}" / "test_results_best.json"
                if not path.is_file():
                    raise ValueError(f"Missing independent run: {path}")
                report = json.loads(path.read_text(encoding="utf-8"))
                if (report.get("seed") != seed or report.get("method") != model
                        or report.get("dataset") != dataset or report.get("checkpoint_type") != "best"
                        or report.get("metric_version") != METRIC_VERSION):
                    raise ValueError(f"Run/seed/metric identity mismatch: {path}")
                if (expected_epochs is not None
                        and (report.get("training_protocol") or {}).get("epochs") != expected_epochs):
                    raise ValueError(f"Expected {expected_epochs} training epochs: {path}")
                training_data = report.get("training_data_signatures")
                source = (report.get("training_source") or {}).get("source_sha256")
                if (not training_data or set(training_data) != {"train", "validation"}
                        or not report.get("test_signature") or not source or not report.get("checkpoint_sha256")
                        or not report.get("model_architecture")):
                    raise ValueError(f"Missing training/data/checkpoint provenance; retrain/evaluate: {path}")
                if source_hash is not None and source != source_hash:
                    raise ValueError(f"Mixed training source versions: {path}")
                source_hash = source
                contract = {
                    "training_data": training_data, "test_data": report["test_signature"],
                    "test_samples": report["test_samples"], "evaluation": report["evaluation_protocol"],
                    "training": report["training_protocol"],
                }
                if dataset in dataset_contracts and contract != dataset_contracts[dataset]:
                    raise ValueError(f"Different data splits/settings within dataset {dataset}: {path}")
                dataset_contracts[dataset] = contract
                if reports and report["model_architecture"] != reports[0]["model_architecture"]:
                    raise ValueError(f"Architecture differs across seeds: {path}")
                report["report_path"] = str(path)
                reports.append(report)
                runs.append(report)
            if len({report["checkpoint_sha256"] for report in reports}) != n_runs:
                raise ValueError(f"Reused checkpoint content across seeds: {model}/{dataset}")
            row = {"model": model, "dataset": dataset, "seeds": ",".join(map(str, seeds)),
                   "n_runs": n_runs, "test_samples": reports[0]["test_samples"], "std_ddof": std_ddof,
                   "metric_version": METRIC_VERSION,
                   "hd95_empty_policy": reports[0]["evaluation_protocol"]["hd95_empty_policy"]}
            for metric in ("dice", "iou", "hd95", "hd95_diagonal"):
                raw = [report["metrics"][metric] for report in reports]
                if any(value is None for value in raw):
                    raise ValueError(f"Undefined {metric} in at least one seed: {model}/{dataset}; inspect coverage")
                values = [float(value) for value in raw]
                if any(math.isnan(value) or value < 0 for value in values):
                    raise ValueError(f"Invalid {metric}: {model}/{dataset}")
                scale = 100.0 if metric in {"dice", "iou"} else 1.0
                values = [scale * value for value in values]
                row[f"{metric}_mean"] = statistics.mean(values)
                row[f"{metric}_std"] = statistics.stdev(values) if std_ddof and all(map(math.isfinite, values)) else None
            for seed, report in zip(seeds, reports):
                for field in ("hd95_valid_n", "hd95_one_empty_n", "hd95_both_empty_n",
                              "hd95_empty_pred_nonempty_gt_n", "hd95_nonempty_pred_empty_gt_n"):
                    row[f"seed{seed}_{field}"] = report["metrics"].get(field)
            summaries.append(row)
    aggregation = ("Full-test metrics from one training run" if n_runs == 1 else
                   f"mean and sample SD of {n_runs} independent full-test run means; no bootstrap")
    return summaries, {"experiment_name": experiment_name, "seeds": seeds, "std_ddof": std_ddof,
                       "n_runs": n_runs, "expected_epochs": expected_epochs,
                       "aggregation": aggregation,
                       "dice_iou_unit": "percent", "hd95_unit": "evaluation-grid spacing units",
                       "dataset_contracts": dataset_contracts, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint-types", nargs="+", choices=("best", "last"), default=["best"])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--experiment-name")
    parser.add_argument("--expected-epochs", type=int, help="Reject reports from a different training budget.")
    parser.add_argument("--configs", nargs="+", default=["busi", "glas", "cvc", "brisc", "isic"])
    parser.add_argument("--models", nargs="+", default=["all"])
    args = parser.parse_args()
    if args.models == ["paper"]:
        from scripts.run_experiments import PAPER_EPOCHS, PAPER_SEEDS, PAPER_VERSION
        if args.seeds is None:
            args.seeds = list(PAPER_SEEDS)
        if len(args.seeds) not in {2, 3} or len(set(args.seeds)) != len(args.seeds):
            parser.error("The paper summary requires two or three distinct independent training seeds")
        if args.expected_epochs is None:
            args.expected_epochs = PAPER_EPOCHS
        if args.experiment_name is None:
            args.experiment_name = f"paper_{args.expected_epochs}e_{len(args.seeds)}seeds_{PAPER_VERSION}"
    if args.expected_epochs is not None:
        if args.expected_epochs < 1:
            parser.error("--expected-epochs must be positive")
        if not args.seeds or not args.experiment_name:
            parser.error("--expected-epochs requires a named seed summary")
    provenance = None
    if args.seeds is not None or args.experiment_name:
        from src.utils.experiment import write_json
        from scripts.run_experiments import resolve_models
        if not args.seeds or not args.experiment_name or args.checkpoint_types != ["best"]:
            parser.error("Seed summary requires --seeds, --experiment-name, and best checkpoints only")
        if Path(args.experiment_name).name != args.experiment_name or any(c in args.experiment_name for c in "\\/:*"):
            parser.error("--experiment-name must be a single directory name")
        try:
            rows, provenance = collect_seed_summary(args.root.resolve(), args.configs, resolve_models(args.models),
                                                     args.seeds, args.experiment_name, args.expected_epochs)
        except ValueError as exc:
            raise SystemExit(f"STOP: {exc}") from exc
    else:
        rows = collect_results(args.root.resolve(), args.checkpoint_types)
    if not rows:
        raise SystemExit(f"No matching flat-layout test reports under {args.root}")
    seed_label = "two" if args.seeds and len(args.seeds) == 2 else "three"
    output = args.output or args.root / (f"{args.experiment_name}_{seed_label}_seed_summary.csv" if provenance else "experiment_summary.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if provenance else FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} checkpoint results: {output}")
    if provenance:
        write_json(output.with_suffix(".json"), provenance)


if __name__ == "__main__":
    main()
