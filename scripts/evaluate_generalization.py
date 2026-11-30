"""Evaluate CVC checkpoints on Kvasir-SEG and ETIS, explicitly or by method."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.experiment import file_sha256, write_json
from src.data.generalization import EXTERNAL_DATASETS


CORE_MODELS = ("unet", "nnunet", "uctransnet", "segmamba", "umamba", "medvkan", "linkan")


def resolve_models(names):
    if names == ["core"]:
        return list(CORE_MODELS)
    if "core" in names or len(set(names)) != len(names) or any(name not in CORE_MODELS for name in names):
        raise ValueError("Use --models core or distinct method names from: " + " ".join(CORE_MODELS))
    return list(names)


def checkpoint_run_dir(path):
    return path.parent.parent if path.parent.name == "checkpoints" else path.parent


def normalize_roots(roots):
    if isinstance(roots, (str, Path)):
        roots = [roots]
    return list(dict.fromkeys(Path(root).resolve() for root in roots))


def valid_run_name(value):
    return (isinstance(value, str) and bool(value) and value not in {".", ".."}
            and Path(value).name == value and not any(ch in value for ch in "\\/*?[]:"))


def checkpoint_candidates(root, model, experiment_name=None):
    aliases = (model, "linkan_kik_mgpg") if model == "linkan" else (model,)
    paths = set()
    for folder in aliases:
        base = Path(root) / folder / "cvc"
        for alias in aliases:
            for pattern in (f"{alias}_best.pth", f"*/{alias}_best.pth", f"*/checkpoints/{alias}_best.pth"):
                for path in base.glob(pattern):
                    run = checkpoint_run_dir(path).name
                    if experiment_name and not (
                        run == experiment_name or re.fullmatch(re.escape(experiment_name) + r"_seed\d+", run)
                    ):
                        continue
                    if path.is_file():
                        paths.add(path.resolve())
    return sorted(paths)


def candidate_identity(path, model):
    """Check sidecar identity; the evaluator also validates the loaded checkpoint."""
    run_dir = checkpoint_run_dir(path)
    match = re.search(r"(?:^|_)seed(\d+)$", run_dir.name)
    seed = int(match.group(1)) if match else None
    identity = {"checkpoint": str(path), "method": model, "seed": seed, "status": "pending",
                "training_run": run_dir.name}
    reports_dir = run_dir / "reports" if (run_dir / "reports").is_dir() else run_dir
    config_path = reports_dir / "run_config.json"
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8-sig"))
            identity["training_epochs"] = config.get("epochs")
            recorded_seed = config.get("seed")
            if recorded_seed is not None:
                if isinstance(recorded_seed, bool) or not isinstance(recorded_seed, int):
                    raise ValueError("Invalid recorded seed")
                if seed is not None and seed != recorded_seed:
                    raise ValueError(f"Folder seed {seed} differs from recorded seed {recorded_seed}")
                identity["seed"] = recorded_seed
            recorded_model = config.get("model_name")
            if recorded_model == "linkan_kik_mgpg":
                recorded_model = "linkan"
            if recorded_model and recorded_model != model:
                raise ValueError(f"Recorded model {recorded_model} differs from requested {model}")
            source = (config.get("_run_metadata") or {}).get("dataset_name") or config.get("dataset_name")
            if source and source != "cvc":
                raise ValueError(f"Recorded source is {source}, expected cvc")
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            identity.update(status="invalid_metadata", error=f"{config_path}: {exc}")
    return identity


def discover_checkpoints(root, models, experiment_name=None, seeds=None, expected_epochs=None,
                         comparison_role="unspecified"):
    """Never choose among multiple runs by timestamp or external-test scores."""
    selected = []
    roots = normalize_roots(root)
    for model in models:
        paths = sorted({path for root in roots for path in checkpoint_candidates(root, model, experiment_name)})
        candidates = [candidate_identity(path, model) for path in paths]
        context = {"comparison_group": experiment_name or "unspecified", "comparison_role": comparison_role,
                   "expected_epochs": expected_epochs, "expected_seeds": seeds,
                   "searched_roots": [str(root) for root in roots]}
        for item in candidates:
            item.update(context)
            item["checkpoint_root"] = next((str(root) for root in roots
                                            if Path(item["checkpoint"]).is_relative_to(root)), None)
            if (expected_epochs is not None and item.get("training_epochs") is not None
                    and item["training_epochs"] != expected_epochs):
                item.update(status="invalid_training_budget",
                            error=f"{item['checkpoint']}: recorded epochs={item['training_epochs']}, expected {expected_epochs}")
        for seed in seeds or [None]:
            matches = candidates if seed is None else [item for item in candidates if item["seed"] == seed]
            error = None
            if not matches:
                error = "missing_checkpoint"
            elif len(matches) > 1:
                known_seeds = [item["seed"] for item in matches]
                if not experiment_name or None in known_seeds or len(set(known_seeds)) != len(known_seeds):
                    error = "ambiguous_checkpoint"
            if error:
                selected.append({**context, "method": model, "seed": seed, "status": error,
                                 "candidates": [item["checkpoint"] for item in matches],
                                 "error": f"{error}: {model}/cvc/seed{seed}; roots={roots}, batch={experiment_name!r}. "
                                          "Specify --experiment-name/--seeds or use explicit --checkpoints."})
            else:
                selected.extend(matches)
    return selected


def load_evaluation_plan(path, roots_override=None):
    plan = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if plan.get("source_dataset") != "cvc" or plan.get("version") != 1:
        raise ValueError("Plan must have version=1 and source_dataset=cvc")
    roots = roots_override or plan.get("checkpoint_roots")
    if not isinstance(roots, (list, tuple)) or not roots:
        raise ValueError("Plan requires nonempty checkpoint_roots")
    roots = normalize_roots(roots)
    groups = plan.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("Plan requires nonempty groups")
    selected, seen = [], set()
    for group in groups:
        name, seeds, epochs = group.get("experiment_name"), group.get("seeds"), group.get("expected_epochs")
        if not valid_run_name(name) or name in seen:
            raise ValueError(f"Invalid or repeated plan batch: {name!r}")
        seen.add(name)
        if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds)
                or any(isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32 for seed in seeds)):
            raise ValueError(f"Invalid expected seeds for {name}")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError(f"Invalid expected_epochs for {name}")
        models = group.get("models")
        if not isinstance(models, list) or not models:
            raise ValueError(f"Missing models for {name}")
        selected.extend(discover_checkpoints(roots, resolve_models(models), name, seeds, epochs,
                                             group.get("comparison_role", "unspecified")))
    return selected, {"plan_path": str(Path(path).resolve()), "plan_sha256": file_sha256(path),
                      "checkpoint_roots": [str(root) for root in roots], "groups": groups,
                      "comparison_note": plan.get("comparison_note")}


def annotate_report(job, result):
    """Keep budget labels in every exported result, including per-image CSV."""
    epochs = (result.get("training_protocol") or {}).get("epochs")
    if job.get("expected_epochs") is not None and epochs != job["expected_epochs"]:
        raise ValueError(f"Reported training epochs={epochs}, expected {job['expected_epochs']}")
    labels = {"comparison_group": job.get("comparison_group", "unspecified"),
              "comparison_role": job.get("comparison_role", "unspecified"), "training_epochs": epochs,
              "training_batch_size": (result.get("training_protocol") or {}).get("batch_size"),
              "expected_epochs": job.get("expected_epochs"), "expected_seeds": job.get("expected_seeds"),
              "training_run": job.get("training_run"), "checkpoint_root": job.get("checkpoint_root")}
    job.update(training_epochs=epochs)
    result.update(labels)
    report_path = Path(job["report_path"])
    write_json(report_path, result)
    text_path = report_path.with_suffix(".txt")
    if text_path.is_file():
        with text_path.open("a", encoding="utf-8") as stream:
            for key, value in labels.items():
                stream.write(f"{key}: {value}\n")
    sample_path = report_path.parent / "sample_metrics.csv"
    if sample_path.is_file():
        with sample_path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        extra = {key: labels[key] for key in
                 ("comparison_group", "comparison_role", "training_epochs", "training_batch_size", "training_run")}
        with sample_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*fields, *(key for key in extra if key not in fields)])
            writer.writeheader()
            writer.writerows({**row, **extra} for row in rows)


def save_summary(batch_dir, jobs, context=None):
    write_json(batch_dir / "jobs.json", {"source_dataset": "cvc", **(context or {}), "jobs": jobs})
    fields = ["source_dataset", "target_dataset", "method", "seed", "checkpoint_path", "checkpoint_sha256",
              "comparison_group", "comparison_role", "training_epochs", "training_batch_size", "expected_epochs", "expected_seeds",
              "training_run", "checkpoint_root",
              "checkpoint_type", "test_samples", "dice", "iou", "hd95", "hd95_valid_n", "hd95_diagonal",
              "threshold", "report_path"]
    rows = []
    for job in jobs:
        if job["status"] != "completed":
            continue
        result = job["result"]
        rows.append({
            **{key: result.get(key) for key in fields if key in result},
            **{key: result["metrics"].get(key) for key in
               ("dice", "iou", "hd95", "hd95_valid_n", "hd95_diagonal")},
            "threshold": result["evaluation_protocol"]["threshold"], "report_path": job["report_path"],
        })
    tables = {"summary.csv": rows}
    for group in {job.get("comparison_group", "unspecified") for job in jobs}:
        tables[f"summary_{group}.csv"] = [row for row in rows if row.get("comparison_group") == group]
    for filename, table in tables.items():
        with (batch_dir / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--checkpoints", nargs="+", type=Path,
                           help="Explicit CVC weights; include run_config.json beside plain state_dict weights.")
    selection.add_argument("--models", nargs="+", choices=("core", *CORE_MODELS),
                           help="core = six selected baselines plus LINKAN, or list individual methods.")
    selection.add_argument("--plan", type=Path, help="JSON plan with explicit batches, expected epochs and seeds per method group.")
    parser.add_argument("--checkpoint-roots", "--checkpoint-root", nargs="+", type=Path,
                        help="Search all supplied roots; equal-priority candidates remain ambiguous.")
    parser.add_argument("--experiment-name", help="Restrict discovery to <batch>_seed<N> or the exact run name.")
    parser.add_argument("--seeds", nargs="+", type=int, help="Expected training seeds; requires --experiment-name.")
    parser.add_argument("--expected-epochs", type=int, help="Require this recorded training budget in --models mode.")
    parser.add_argument("--datasets", nargs="+", choices=EXTERNAL_DATASETS, default=list(EXTERNAL_DATASETS))
    parser.add_argument("--model-name", help="Optional model name, applied to every supplied checkpoint.")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs" / "generalization" / "cvc")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size-test", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--hd95-workers", type=int, default=4)
    parser.add_argument("--max-saved-predictions", type=int, default=20)
    parser.add_argument("--save-all-predictions", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.batch_size_test < 1 or args.num_workers < 0 or args.hd95_workers < 1:
        parser.error("batch-size-test/hd95-workers must be positive and num-workers non-negative")
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("Duplicate target datasets")
    if args.experiment_name and not valid_run_name(args.experiment_name):
        parser.error("--experiment-name must be a single run or batch name")
    if not args.models and (args.experiment_name or args.seeds or args.expected_epochs is not None):
        parser.error("--experiment-name/--seeds/--expected-epochs apply to --models discovery only")
    if not args.checkpoints and args.model_name:
        parser.error("--model-name applies to explicit --checkpoints only; discovery uses each selected method")
    if args.expected_epochs is not None and args.expected_epochs < 1:
        parser.error("--expected-epochs must be positive")
    if args.seeds and (not args.experiment_name or len(set(args.seeds)) != len(args.seeds)
                       or any(seed < 0 or seed >= 2**32 for seed in args.seeds)):
        parser.error("--seeds requires --experiment-name and distinct seeds in [0, 2**32)")
    roots = normalize_roots(args.checkpoint_roots or [PROJECT_ROOT / "outputs"])
    context = {"checkpoint_roots": [str(root) for root in roots]}
    if args.plan:
        try:
            selection, context = load_evaluation_plan(args.plan, args.checkpoint_roots)
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            parser.error(str(exc))
    elif args.models:
        try:
            models = resolve_models(args.models)
        except ValueError as exc:
            parser.error(str(exc))
        selection = discover_checkpoints(roots, models, args.experiment_name, args.seeds, args.expected_epochs)
    else:
        checkpoints = [path.resolve() for path in args.checkpoints]
        if len(set(checkpoints)) != len(checkpoints):
            parser.error("Duplicate checkpoints")
        for path in checkpoints:
            if not path.is_file():
                parser.error(f"Checkpoint does not exist: {path}")
        selection = [{"checkpoint": str(path), "method": args.model_name, "seed": None, "status": "pending",
                      "comparison_group": "explicit_checkpoints", "comparison_role": "unspecified",
                      "training_run": checkpoint_run_dir(path).name}
                     for path in checkpoints]
    batch_dir = args.output_root.resolve() / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
    jobs = []
    for checkpoint_index, item in enumerate(selection, 1):
        if item["status"] != "pending":
            for name in args.datasets:
                jobs.append({**item, "target_dataset": name})
            print(f"[{item['status']}] {item['error']}", file=sys.stderr)
            for candidate in item.get("candidates", []):
                print(f"  {candidate}", file=sys.stderr)
            continue
        checkpoint = Path(item["checkpoint"])
        checksum = file_sha256(checkpoint)
        for name in args.datasets:
            report_dir = (batch_dir / item["comparison_group"]
                          / f"{checkpoint_index:03d}_{checkpoint.parent.name}_{checkpoint.stem}_{checksum[:12]}" / name)
            command = [sys.executable, str(PROJECT_ROOT / "main.py"), "--mode", "test", "--config", "cvc",
                       "--model", str(checkpoint), "--external-dataset", name,
                       "--external-data-root", str(args.data_root.resolve()), "--report-dir", str(report_dir),
                       "--device", args.device, "--batch-size-test", str(args.batch_size_test),
                       "--num-workers", str(args.num_workers), "--hd95-workers", str(args.hd95_workers),
                       "--max-saved-predictions", str(args.max_saved_predictions),
                       "--result-name", "evaluation.txt", "--sample-metrics-name", "sample_metrics.csv",
                       "--prediction-dir-name", "predictions", "--diagnostic-outlier-percent", "0"]
            if item["method"]:
                command.extend(["--model-name", item["method"]])
            if item.get("expected_epochs") is not None:
                command.extend(["--expected-training-epochs", str(item["expected_epochs"])])
            if args.save_all_predictions:
                command.append("--save-all-predictions")
            jobs.append({**item, "checkpoint_sha256": checksum, "target_dataset": name,
                         "report_path": str(report_dir / "evaluation.json"), "command": command,
                         "status": "pending"})
    unresolved = any(job["status"] != "pending" for job in jobs)
    if args.dry_run:
        for job in jobs:
            if job["status"] == "pending":
                print(f"[Ready] {job['comparison_group']} | epochs={job.get('training_epochs', job.get('expected_epochs'))} | "
                      f"{job['method'] or 'auto'}/cvc/seed{job['seed']} -> {job['target_dataset']}")
                print(subprocess.list2cmdline(job["command"]) if sys.platform == "win32" else shlex.join(job["command"]))
        print(f"Ready {sum(job['status'] == 'pending' for job in jobs)}/{len(jobs)} evaluations.")
        if unresolved:
            raise SystemExit(1)
        return
    batch_dir.mkdir(parents=True, exist_ok=False)
    save_summary(batch_dir, jobs, context)
    if unresolved and not args.continue_on_error:
        print(f"Checkpoint selection is incomplete; see {batch_dir / 'jobs.json'}. "
              "Use --continue-on-error to evaluate resolved methods.", file=sys.stderr)
        raise SystemExit(1)
    for job in jobs:
        if job["status"] != "pending":
            continue
        job["status"] = "running"
        save_summary(batch_dir, jobs, context)
        try:
            completed = subprocess.run(job["command"], cwd=PROJECT_ROOT)
            job["returncode"] = completed.returncode
            if completed.returncode:
                raise RuntimeError(f"Evaluator exited with code {completed.returncode}")
            result = json.loads(Path(job["report_path"]).read_text(encoding="utf-8"))
            if (result.get("source_dataset") != "cvc" or result.get("target_dataset") != job["target_dataset"]
                    or result.get("checkpoint_sha256") != job["checkpoint_sha256"]
                    or (job["method"] and result.get("method") != job["method"])
                    or (job["seed"] is not None and result.get("seed") != job["seed"])
                    or result.get("test_samples") != EXTERNAL_DATASETS[job["target_dataset"]]):
                raise ValueError("Evaluator returned inconsistent checkpoint or cohort provenance")
            annotate_report(job, result)
            job.update(status="completed", result=result)
        except Exception as exc:
            job.update(status="failed", error=str(exc))
            print(f"[FAILED] {job['checkpoint']} -> {job['target_dataset']}: {exc}", file=sys.stderr)
            if not args.continue_on_error:
                break
        finally:
            save_summary(batch_dir, jobs, context)
    completed_count = sum(job["status"] == "completed" for job in jobs)
    print(f"Completed {completed_count}/{len(jobs)} external evaluations. Reports: {batch_dir}")
    if completed_count != len(jobs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
