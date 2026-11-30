"""Run the eight implemented GlaS ablations with separate independent-seed groups."""

import argparse
import copy
import csv
import json
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs import MAIN_MODEL_NAME, load_dataset_config
from src.utils.experiment import DEFAULT_OUTPUT_ROOT, write_json
from scripts.summarize_experiments import collect_seed_summary, parse_result_file

BASE_CONFIG = "configs/glas.yaml"

# Paths refer to the flattened train configuration returned by the shared loader.
VARIANTS = {
    "full": ("完整 LINKAN", {}),
    "no_kik": ("去掉 KIK", {"linkan_use_kik": False}),
    "no_mgpg": ("去掉 MGPG", {"linkan_use_mgpg": False}),
    "no_pbsf": ("去掉门控 PBSF", {"linkan_use_ubsf": False}),
    "no_edge_loss": ("取消边界损失", {"loss.weights.edge": 0.0}),
    "inner_mlp": ("Inner 换成参数匹配 MLP", {"architecture.kik.inner_projection": "matched_mlp"}),
    "outer_mlp": ("Outer 换成参数匹配 MLP", {"architecture.kik.outer_projection": "matched_mlp"}),
    "all_mlp": ("全部换成参数匹配 MLP", {
        "architecture.kik.inner_projection": "matched_mlp",
        "architecture.kik.outer_projection": "matched_mlp",
    }),
}


def apply_ablation(full_config, variant):
    """Compatibility import; the historical eight-group runner is unchanged."""
    from scripts.ablation_variants import apply_ablation as apply_shared_ablation
    return apply_shared_ablation(full_config, variant)


def load_ablation_config(variant):
    return apply_ablation(load_dataset_config(BASE_CONFIG, PROJECT_ROOT), variant)


def validate_configs():
    """Keep the shared GlaS baseline fixed for this experiment suite."""
    baseline = load_dataset_config(BASE_CONFIG, PROJECT_ROOT)
    cfg = baseline["train"]
    if (cfg["architecture"]["decoder"]["type"] != "legacy"
            or cfg["architecture"]["pbsf"]["fusion_type"] != "gated"
            or cfg["architecture"]["pbsf"]["gated"]["protection_mode"] != "learned"
            or cfg["architecture"].get("mgpg_guidance", {}).get("enabled", True) is not True
            or cfg["model_name"] != MAIN_MODEL_NAME
            or not all(cfg.get(key, True) for key in
                       ("linkan_use_kik", "linkan_use_mgpg", "linkan_use_ubsf", "use_edge_aux"))
            or cfg["linkan_kik_block_type"] != "kik"
            or cfg["linkan_gradient_prior_type"] != "mgpg"
            or cfg["linkan_skip_fusion_type"] != "pbsf"
            or not all(cfg["architecture"]["kik"][key] for key in ("use_inner", "use_outer"))
            or any(cfg["architecture"]["kik"].get(key, "kan") != "kan"
                   for key in ("inner_projection", "outer_projection"))
            or cfg["epochs"] != 500 or cfg["batch_size"] != 8
            or cfg["validation"]["seed"] != 42
            or cfg["resize"] != [256, 256]
            or cfg["loss"]["normalize_active_loss_weights"]):
        raise ValueError("Expected legacy/gated, 500 epochs, batch 8, split seed 42, 256x256, fixed loss weights")
    return baseline


def build_commands(args):
    commands = []
    for variant in args.variants:
        command = [sys.executable, str(PROJECT_ROOT / "scripts/run_experiments.py"),
                   args.action, "--configs", BASE_CONFIG, "--models", MAIN_MODEL_NAME,
                   "--output-root", str(args.root)]
        if args.action in {"train", "check"}:
            command.extend(["--ablation", variant])
        command.extend(["--devices", *args.devices] if args.devices else ["--device", args.device])
        if args.action == "check":
            command.extend(["--batch-size", "8"])
        else:
            command.extend(["--seeds", *map(str, args.seeds), "--experiment-name",
                            f"{args.experiment_name}_{variant}"])
            if args.num_workers is not None:
                command.extend(["--num-workers", str(args.num_workers)])
        if args.resume:
            command.append("--resume")
            if args.resume_source_policy != "strict":
                command.extend(["--resume-source-policy", args.resume_source_policy])
        if args.continue_on_error:
            command.append("--continue-on-error")
        if args.dry_run:
            command.append("--dry-run")
        commands.append(command)
    return commands


def summarize(args):
    rows, provenance, common_contract, common_source = [], {}, None, None
    for variant in args.variants:
        group = f"{args.experiment_name}_{variant}"
        summaries, details = collect_seed_summary(args.root, [BASE_CONFIG], [MAIN_MODEL_NAME], args.seeds, group)
        expected = load_ablation_config(variant)["train"]
        # Architecture reports alone do not distinguish Inner/Outer replacements.
        # Verify the saved effective configuration as well as the report provenance.
        for report in details["runs"]:
            path = Path(report["report_path"]).parent / "run_config.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            differing = [key for key, value in expected.items()
                         if key not in {"seed", "num_workers"} and saved.get(key) != value]
            if differing:
                raise ValueError(f"Saved settings differ from {variant}: {differing}: {path}")
        contract = copy.deepcopy(details["dataset_contracts"]["glas"])
        # This is the only intended training-protocol difference across variants.
        if variant == "no_edge_loss":
            baseline = load_dataset_config(BASE_CONFIG, PROJECT_ROOT)["train"]
            contract["training"]["loss"]["weights"]["edge"] = baseline["loss"]["weights"]["edge"]
        source = details["runs"][0]["training_source"]["source_sha256"]
        if common_contract is not None and (contract != common_contract or source != common_source):
            raise ValueError(f"Mixed source, data splits, evaluation or training protocols: {variant}")
        common_contract, common_source = contract, source
        row = {"variant": variant, "label": VARIANTS[variant][0], **summaries[0]}
        budgets = [parse_result_file(Path(run["report_path"]).with_suffix(".txt")) for run in details["runs"]]
        for key in ("params_m", "flops_g"):
            values = [budget.get(key) for budget in budgets]
            if any(value is None for value in values) or len(set(values)) != 1:
                raise ValueError(f"Missing or inconsistent {key}: {variant}")
            row[key] = float(values[0])
        rows.append(row)
        provenance[variant] = details
    output = args.output or args.root / f"{args.experiment_name}_summary.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output.with_suffix(".json"), provenance)
    lines = ["| 实验 | Dice (%) ↑ | IoU (%) ↑ | HD95 ↓ | 参数 (M) | FLOPs (G) |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        cells = [f"{row[key + '_mean']:.2f} ± {row[key + '_std']:.2f}"
                 if row[key + '_std'] is not None else f"{row[key + '_mean']} (SD undefined)"
                 for key in ("dice", "iou", "hd95")]
        lines.append(f"| {row['label']} | {' | '.join(cells)} | {row['params_m']:.4f} | {row['flops_g']:.4f} |")
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} variants: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train", "test", "summarize"))
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    parser.add_argument("--experiment-name", default="glas_ablation_kik_guided_v3")
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument("--device", default="cuda:0")
    devices.add_argument("--devices", nargs="+")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-source-policy", choices=("strict", "checkpoint"), default="strict",
                        help="checkpoint: continue compatible saved states using the current source.")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if len(set(args.variants)) != len(args.variants):
        parser.error("Variants must not repeat")
    if (len(args.seeds) not in {2, 3} or len(set(args.seeds)) != len(args.seeds)
            or any(seed < 0 or seed >= 2**32 for seed in args.seeds)):
        parser.error("Two or three distinct seeds in [0, 2**32) are required")
    if (args.experiment_name in {"", ".", ".."}
            or any(char in args.experiment_name for char in "\\/:*?\"<>|")):
        parser.error("Experiment name must be a single directory name")
    if args.resume and args.action != "train":
        parser.error("--resume applies only to train")
    if args.resume_source_policy != "strict" and not args.resume:
        parser.error("--resume-source-policy checkpoint requires train --resume")
    if args.num_workers is not None and (args.num_workers < 0 or args.action not in {"train", "test"}):
        parser.error("--num-workers applies only to train/test and must be nonnegative")
    if args.dry_run and args.action == "summarize":
        parser.error("summarize requires completed independent runs")
    try:
        validate_configs()
        if args.action == "summarize":
            summarize(args)
        else:
            failures = []
            for command in build_commands(args):
                print(subprocess.list2cmdline(command), flush=True)
                result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
                if result.returncode:
                    failures.append({"command": command, "returncode": result.returncode})
                    if not args.continue_on_error:
                        break
            if failures:
                raise ValueError(f"Failed commands: {failures}")
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"STOP: {exc}") from exc


if __name__ == "__main__":
    main()
