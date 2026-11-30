"""Run CVC/GlaS ablations and single-seed hyperparameter sensitivity sweeps."""

import argparse
import copy
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs import MAIN_MODEL_NAME, load_dataset_config
from src.utils.experiment import DEFAULT_OUTPUT_ROOT, write_json
from scripts.ablation_variants import SENSITIVITY_TEST_COUNTS, SUITES, TABLES, VARIANTS, apply_ablation
from scripts.summarize_experiments import collect_seed_summary, parse_result_file


def effective_config(dataset, variant, args):
    full = apply_ablation(load_dataset_config(dataset, PROJECT_ROOT, MAIN_MODEL_NAME), variant)
    full["train"].update(epochs=args.epochs, batch_size=args.batch_size)
    if args.num_workers is not None:
        full["train"]["num_workers"] = args.num_workers
    return full


def validate_baselines(configs, *, sensitivity=False):
    for dataset in configs:
        cfg = load_dataset_config(dataset, PROJECT_ROOT, MAIN_MODEL_NAME)["train"]
        arch = cfg["architecture"]
        if (arch["decoder"]["type"] != "legacy" or arch["pbsf"]["fusion_type"] != "gated"
                or arch["pbsf"]["gated"]["protection_mode"] != "learned"
                or arch["kik"]["positions"] != "deep3"
                or not all(arch["kik"][key] for key in ("use_inner", "use_outer"))
                or arch["kik"]["feedback_mode"] != "residual"
                or any(arch["kik"].get(key, "kan") != "kan"
                       for key in ("inner_projection", "outer_projection"))
                or arch.get("mgpg_guidance", {}).get("enabled", True) is not True
                or not all(cfg.get(key, True) for key in
                           ("linkan_use_kik", "linkan_use_mgpg", "linkan_use_ubsf", "use_edge_aux"))
                or cfg["linkan_kik_block_type"] != "kik"
                or cfg["linkan_gradient_prior_type"] != "mgpg"
                or cfg["linkan_skip_fusion_type"] != "pbsf"
                or cfg.get("linkan_mgpg_operator_mode", "full") != "full"
                or cfg["resize"] != [256, 256] or cfg["validation"]["seed"] != 42
                or cfg["loss"]["normalize_active_loss_weights"]):
            raise ValueError(f"{dataset}: baseline must use KIK-guided MGPG and gated PBSF")
        if sensitivity and (any(arch["kik"]["window_sizes"].get(f"enc{stage}") != 8 for stage in (2, 3, 4))
                            or cfg["loss"]["segmentation"]["bce"] != 0.5
                            or cfg["loss"]["segmentation"]["dice"] != 0.5
                            or cfg["loss"]["weights"]["aux_d3"] != 0.05
                            or cfg["loss"]["weights"]["edge"] != 0.05):
            raise ValueError(f"{dataset}: sensitivity reference requires window size 8, BCE/Dice "
                             "weights (0.5, 0.5), and auxiliary/edge weights 0.05")


def validate_sensitivity_data(configs):
    from src.data.dataset import collect_paired_dirs

    for dataset in configs:
        config = load_dataset_config(dataset, PROJECT_ROOT, MAIN_MODEL_NAME)
        train, test = config["train"], config["test"]
        images, _ = collect_paired_dirs(test["test_image_dir"], test["test_label_dir"],
                                        train["image_ext"], train["label_ext"], strict=True)
        expected = SENSITIVITY_TEST_COUNTS[dataset]
        if len(images) != expected:
            raise ValueError(f"{dataset}: sensitivity test split requires {expected} pairs, found {len(images)}")
        if dataset == "glas":
            train_dir = Path(train["data_root"])
            train_images, _ = collect_paired_dirs(
                train_dir / train.get("img_subdir", "images"), train_dir / train.get("label_subdir", "labels"),
                train["image_ext"], train["label_ext"], strict=True)
            if len(train_images) != 68:
                raise ValueError(f"glas: existing training pool requires 68 pairs, found {len(train_images)}")
            train_ids = {Path(path).stem for path in train_images}
            if train_ids.intersection(Path(path).stem for path in images):
                raise ValueError("glas: training pool and test set contain overlapping image IDs")


def build_commands(args):
    commands = []
    for variant in args.variants:
        command = [sys.executable, str(PROJECT_ROOT / "scripts/run_experiments.py"), args.action,
                   "--configs", *args.configs, "--models", MAIN_MODEL_NAME, "--output-root", str(args.root),
                   "--no-outcomes-json"]
        command.extend(["--devices", *args.devices] if args.devices else ["--device", args.device])
        if args.action in {"train", "check"}:
            command.extend(["--ablation", variant, "--batch-size", str(args.batch_size)])
        if args.action == "train":
            command.extend(["--epochs", str(args.epochs)])
            if args.resume_source_policy != "strict":
                command.extend(["--resume-source-policy", args.resume_source_policy])
        if args.action in {"train", "test"}:
            command.extend(["--seeds", *map(str, args.seeds), "--experiment-name",
                            f"{args.experiment_name}_{variant}"])
            if args.num_workers is not None:
                command.extend(["--num-workers", str(args.num_workers)])
        for flag, enabled in (("--resume", args.resume), ("--dry-run", args.dry_run),
                              ("--continue-on-error", args.continue_on_error)):
            if enabled:
                command.append(flag)
        commands.append((variant, command))
    return commands


def write_plan(args):
    jobs = []
    for dataset in args.configs:
        for variant in args.variants:
            full = effective_config(dataset, variant, args)
            for seed in args.seeds:
                config = copy.deepcopy(full)
                config["train"]["seed"] = seed
                run = f"{args.experiment_name}_{variant}_seed{seed}"
                jobs.append({"dataset": dataset, "variant": variant, "seed": seed,
                             "run_name": run, "run_dir": str(args.root / MAIN_MODEL_NAME / dataset / run),
                             "effective_config": config})
    path = args.root / f"{args.experiment_name}_plan.json"
    write_json(path, {"experiment_name": args.experiment_name, "suite": args.suite,
                      "epochs": args.epochs, "batch_size": args.batch_size, "seeds": args.seeds,
                      "n_runs": len(jobs), "jobs": jobs})
    return path


def validate_saved_run(saved, expected, report, variant, epochs, seed):
    differences = [key for key, value in expected.items()
                   if key not in {"seed", "num_workers"} and saved.get(key) != value]
    if differences or saved.get("seed") != seed:
        raise ValueError(f"Saved config differs from {variant}/seed{seed}: {differences}")
    metadata = saved.get("_run_metadata") or {}
    if metadata.get("ablation") != variant:
        raise ValueError(f"Missing/wrong saved ablation identity: {variant}/seed{seed}")
    for key, value in report["training_protocol"].items():
        if saved.get(key) != value:
            raise ValueError(f"Report differs from saved training protocol: {variant}/{key}")
    if saved["epochs"] != epochs:
        raise ValueError(f"Wrong training budget: {variant}")


def normalize_declared_loss_changes(contract, baseline, variant):
    """Compare protocols while allowing only this variant's declared loss changes."""
    normalized = copy.deepcopy(contract)
    for path in VARIANTS[variant][1]:
        if not path.startswith(("loss.weights.", "loss.segmentation.")):
            continue
        parts = path.split(".")
        current, reference = normalized["training"], baseline
        for part in parts[:-1]:
            current, reference = current[part], reference[part]
        current[parts[-1]] = copy.deepcopy(reference[parts[-1]])
    return normalized


def summarize(args):
    sensitivity = args.suite == "sensitivity"
    rows, provenance, contracts, hashes = [], {}, {}, set()
    common_source = None
    for variant in args.variants:
        summaries, details = collect_seed_summary(
            args.root, args.configs, [MAIN_MODEL_NAME], args.seeds,
            f"{args.experiment_name}_{variant}", expected_epochs=args.epochs,
            allow_single_run=sensitivity)
        for report in details["runs"]:
            dataset, seed = report["dataset"], report["seed"]
            directory = Path(report["report_path"]).parent
            saved = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
            validate_saved_run(saved, effective_config(dataset, variant, args)["train"],
                               report, variant, args.epochs, seed)
            completion = directory / "summary.json"
            if (not completion.is_file()
                    or json.loads(completion.read_text(encoding="utf-8")).get("last_epoch") != args.epochs):
                raise ValueError(f"Training has not completed its full budget: {directory}")
            digest = report["checkpoint_sha256"]
            if digest in hashes:
                raise ValueError(f"Checkpoint content reused across ablation runs: {directory}")
            hashes.add(digest)
        for dataset, contract in details["dataset_contracts"].items():
            if sensitivity and contract["test_samples"] != SENSITIVITY_TEST_COUNTS[dataset]:
                raise ValueError(f"{dataset}: sensitivity results must use all {SENSITIVITY_TEST_COUNTS[dataset]} test pairs")
            baseline = load_dataset_config(dataset, PROJECT_ROOT, MAIN_MODEL_NAME)["train"]
            normalized = normalize_declared_loss_changes(contract, baseline, variant)
            if dataset in contracts and normalized != contracts[dataset]:
                raise ValueError(f"Mixed data splits, training or evaluation protocols: {dataset}/{variant}")
            contracts[dataset] = normalized
        source = details["runs"][0]["training_source"]["source_sha256"]
        if common_source is not None and source != common_source:
            raise ValueError(f"Mixed training source versions: {variant}")
        common_source = source
        for summary in summaries:
            row = {"variant": variant, "label": VARIANTS[variant][0], **summary}
            runs = [report for report in details["runs"] if report["dataset"] == summary["dataset"]]
            budgets = [parse_result_file(Path(report["report_path"]).with_suffix(".txt")) for report in runs]
            for key in ("params_m", "flops_g"):
                values = [float(budget.get(key, "nan")) for budget in budgets]
                minimum = 0.0 if key == "params_m" else 1e-12
                if any(not math.isfinite(v) or v < minimum for v in values) or len(set(values)) != 1:
                    raise ValueError(f"Missing, failed or inconsistent {key}: {summary['dataset']}/{variant}")
                row[key] = values[0]
            rows.append(row)
        provenance[variant] = details
    output = args.output or args.root / f"{args.experiment_name}_summary.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output.with_suffix(".json"), provenance)
    description = (f"单次训练（seed={args.seeds[0]}）的完整测试集指标。HD95 单位为评估网格像素。"
                   if sensitivity else "三次独立训练的完整测试集均值 ± 样本标准差（ddof=1）；HD95单位为评估网格像素。")
    lines = [description, ""]
    tables = {"sensitivity": SUITES["sensitivity"]} if sensitivity else TABLES
    for table, variants in tables.items():
        selected = [v for v in variants if v in args.variants]
        if not selected:
            continue
        lines.extend([f"## {table}", "", "| 数据集 | 配置 | Dice (%) ↑ | IoU (%) ↑ | HD95 (px) ↓ | Params (M) | FLOPs (G) |",
                      "|---|---|---:|---:|---:|---:|---:|"])
        for dataset in args.configs:
            for variant in selected:
                row = next(r for r in rows if r["dataset"] == dataset and r["variant"] == variant)
                cells = []
                for key in ("dice", "iou", "hd95"):
                    mean, sd = row[f"{key}_mean"], row[f"{key}_std"]
                    if sensitivity:
                        cells.append(f"{mean:.2f}")
                    else:
                        cells.append(f"{mean:.2f} ± {sd:.2f}" if sd is not None else f"{mean} (SD undefined)")
                lines.append(f"| {dataset} | {row['label']} | {' | '.join(cells)} | {row['params_m']:.4f} | {row['flops_g']:.4f} |")
        lines.append("")
    output.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {len(rows)} dataset/variant summaries: {output}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "check", "train", "test", "summarize"))
    parser.add_argument("--configs", nargs="+", choices=("cvc", "glas"), default=["cvc", "glas"])
    parser.add_argument("--suite", choices=tuple(SUITES), default="revision")
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int,
                        help="Defaults to 42 for sensitivity and 42 43 44 for ablations")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--experiment-name")
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument("--device", default="cuda:0")
    devices.add_argument("--devices", nargs="+")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save-plan", action="store_true", help="Save the plan as a JSON file")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-source-policy", choices=("strict", "checkpoint"), default="strict",
                        help="checkpoint: continue compatible saved states using the current source.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args(argv)
    args.variants = args.variants or list(SUITES[args.suite])
    sensitivity = args.suite == "sensitivity"
    seed_count = 1 if sensitivity else 3
    args.seeds = args.seeds or ([42] if sensitivity else [42, 43, 44])
    if (len(args.seeds) != seed_count or len(set(args.seeds)) != seed_count
            or any(seed < 0 or seed >= 2**32 for seed in args.seeds)):
        parser.error(f"Suite {args.suite} requires {seed_count} distinct seed(s) in [0, 2**32)")
    if len(set(args.variants)) != len(args.variants) or len(set(args.configs)) != len(args.configs):
        parser.error("Variants and datasets must not repeat")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive")
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("num-workers must be nonnegative")
    if args.num_workers is not None and args.action == "check":
        parser.error("check uses zero loader workers; omit --num-workers")
    if args.save_plan and args.action != "plan":
        parser.error("--save-plan applies only to plan")
    if args.resume and args.action != "train":
        parser.error("--resume applies only to train")
    if args.resume_source_policy != "strict" and not args.resume:
        parser.error("--resume-source-policy checkpoint requires train --resume")
    if args.dry_run and args.action not in {"check", "train", "test"}:
        parser.error("--dry-run applies only to check/train/test")
    if args.experiment_name is None:
        prefix = "sensitivity" if sensitivity else "ablation"
        seed_label = f"1seed{args.seeds[0]}" if sensitivity else "3seeds"
        version = "v3" if sensitivity else "v2"
        args.experiment_name = f"{prefix}_kik_guided_{args.epochs}e_b{args.batch_size}_{seed_label}_{version}"
    if (args.experiment_name in {"", ".", ".."}
            or any(c in args.experiment_name for c in '\\/:*?"<>|')):
        parser.error("Experiment name must be a single directory name")
    devices = ["cuda:0" if d == "cuda" else d for d in (args.devices or [args.device])]
    if len(set(devices)) != len(devices):
        parser.error("Devices must not repeat")
    args.root = args.root.expanduser().resolve()
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        sensitivity = args.suite == "sensitivity"
        validate_baselines(args.configs, sensitivity=sensitivity)
        if sensitivity and args.action in {"train", "test"} and not args.dry_run:
            validate_sensitivity_data(args.configs)
        if args.action == "plan":
            n_runs = len(args.variants) * len(args.configs) * len(args.seeds)
            print(f"Plan {args.experiment_name}: {n_runs} runs, {args.epochs} epochs, batch size {args.batch_size}")
            print(f"Datasets: {', '.join(args.configs)}; seeds: {', '.join(map(str, args.seeds))}")
            print(f"Variants: {', '.join(args.variants)}")
            if args.save_plan:
                print(f"Saved {write_plan(args)}")
        elif args.action == "summarize":
            summarize(args)
        else:
            failures = []
            for variant, command in build_commands(args):
                print(subprocess.list2cmdline(command), flush=True)
                result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
                if result.returncode:
                    failures.append({"variant": variant, "returncode": result.returncode})
                    if not args.continue_on_error:
                        break
            if failures:
                raise ValueError(f"Failed variants: {failures}; see the terminal output for dataset/seed details")
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f"STOP: {exc}") from exc


if __name__ == "__main__":
    main()
