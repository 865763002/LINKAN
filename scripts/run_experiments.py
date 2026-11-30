"""Run dataset/model jobs sequentially or with one worker per selected GPU."""

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime, timezone
import json
import io
import pickle
from queue import Empty, Queue
import subprocess
import sys
import zipfile
from threading import Event, Lock
from pathlib import Path
from time import monotonic

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs import MAIN_MODEL_NAME
from src.utils.experiment import DEFAULT_OUTPUT_ROOT, write_json

# Registered comparison methods plus the proposed method, without aliases.
COMPARISON_MODELS = (
    "nnunet", "attunet", "unet_plus_plus", "unext", "rolling_unet", "umamba", "ukan",
    "unet", "uctransnet", "vmunet", "eccomamba", "repsegnet", "lkcanet", "transunet",
    "swin_unet", "h2former", "missformer", "condseg", "nnwnet", "zig_rir", "cenet", "gms", "kmunet", "segmamba", "medvkan", "medclipseg",
    "cswinunetr", "pmrnet", "kanainet", "asymnet", MAIN_MODEL_NAME,
)

PAPER_MODELS = (
    "nnunet", "attunet", "unet_plus_plus", "unext", "rolling_unet", "umamba", "ukan",
    "unet", "uctransnet", "vmunet", "eccomamba", "repsegnet", "lkcanet", "transunet",
    "zig_rir", "cenet", "segmamba", "kmunet", "medvkan", MAIN_MODEL_NAME,
)
PAPER_EPOCHS = 100
PAPER_SEEDS = (42, 43)
PAPER_BATCH_SIZE = 4
PAPER_VERSION = "v5"
REUSE_EXPERIMENTS = (
    "revision_3seeds_v2", "glas_kik_guided_mgpg", "segmamba2d",
    "kmunet_comparison", "glas_ablation_gated_legacy_v1_full",
)


def resolve_models(models):
    if models == ["all"]:
        return list(COMPARISON_MODELS)
    if models == ["paper"]:
        return list(PAPER_MODELS)
    if models and ({"all", "paper"}.intersection(models) or len(set(models)) != len(models)):
        raise ValueError("Use --models all or --models paper alone, or a list of distinct model names")
    return models or [None]


def build_command(config, model, device, args, seed=None):
    if args.action == "check":
        command = [sys.executable, str(PROJECT_ROOT / "scripts/check_runtime.py"),
                   "--configs", config, "--device", device]
        if model:
            command.extend(["--models", model])
        if args.sample_only:
            command.append("--sample-only")
    else:
        if args.action == "train" and args.resume:
            command = [sys.executable, str(PROJECT_ROOT / "scripts/resume_train.py")]
        else:
            command = [sys.executable, str(PROJECT_ROOT / "main.py"), "--mode", args.action]
        command.extend(["--config", config, "--device", device])
        if model:
            command.extend(["--model-name", model])
        command.extend(["--output-root", str(args.output_root)])
        if args.num_workers is not None:
            command.extend(["--num-workers", str(args.num_workers)])
        if args.action == "test":
            command.extend(["--result-name", "test_results_best.txt",
                            "--sample-metrics-name", "sample_metrics_best.csv",
                            "--prediction-dir-name", "validation_best"])
            if seed is not None:
                from configs import load_dataset_config
                full = load_dataset_config(config, PROJECT_ROOT, model)
                checkpoint = (args.output_root / full["train"]["model_name"] / full["name"]
                              / f"{args.experiment_name}_seed{seed}" / f"{full['train']['model_name']}_best.pth")
                command.extend(["--model", str(checkpoint)])
        elif seed is not None:
            command.extend(["--seed", str(seed), "--run-name", f"{args.experiment_name}_seed{seed}"])
        if args.action == "train" and args.resume:
            from configs import load_dataset_config
            full = load_dataset_config(config, PROJECT_ROOT, model)
            run_dir = (args.output_root / full["train"]["model_name"] / full["name"]
                       / f"{args.experiment_name}_seed{seed}")
            if run_dir.is_dir():
                command.append("--resume")
    if args.batch_size is not None:
        flag = "--batch-size-test" if args.action == "test" else "--batch-size"
        command.extend([flag, str(args.batch_size)])
    if args.epochs is not None:
        command.extend(["--epochs", str(args.epochs)])
    if args.skip_test:
        command.append("--skip-test")
    if getattr(args, "ablation", None):
        command.extend(["--ablation", args.ablation])
    if args.action == "train" and args.resume and getattr(args, "resume_source_policy", "strict") != "strict":
        command.extend(["--resume-source-policy", args.resume_source_policy])
    return command


def checkpoint_metadata(path):
    """Read checkpoint identity/epochs without importing Torch or loading tensor storage."""
    if not zipfile.is_zipfile(path):
        import torch
        return torch.load(path, map_location="meta", weights_only=False)

    class MetadataOnly(pickle.Unpickler):
        def persistent_load(self, identifier):
            return None

        def find_class(self, module, name):
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            if module.startswith("torch"):
                return lambda *args, **kwargs: None
            raise pickle.UnpicklingError(f"Unsupported checkpoint metadata: {module}.{name}")

    try:
        with zipfile.ZipFile(path) as archive:
            member = next(name for name in archive.namelist() if name.endswith("/data.pkl"))
            return MetadataOnly(io.BytesIO(archive.read(member))).load()
    except (pickle.UnpicklingError, StopIteration) as exc:
        raise ValueError(f"Cannot inspect checkpoint metadata: {path}: {exc}") from exc


def completed_training_commands(config, model, device, args, seed, report_paths=None):
    """Avoid resuming completed weights; schedule only missing/stale tests."""
    if args.action != "train" or not args.resume:
        return None
    from configs import load_dataset_config
    from src.utils.experiment import file_sha256
    from src.utils.metrics import METRIC_VERSION

    full = load_dataset_config(config, PROJECT_ROOT, model)
    name, dataset = full["train"]["model_name"], full["name"]
    run_dir = args.output_root / name / dataset / f"{args.experiment_name}_seed{seed}"
    config_path, checkpoint = run_dir / "run_config.json", run_dir / f"{name}_last.pth"
    if not config_path.is_file() or not checkpoint.is_file():
        return None
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(saved, dict):
        raise ValueError(f"Invalid saved run config: {config_path}")
    if saved.get("model_name") != name or saved.get("seed") != seed:
        raise ValueError(f"Run identity mismatch: {config_path}")
    target = int(args.epochs if args.epochs is not None else saved["epochs"])
    if int(saved["epochs"]) != target:
        raise ValueError(f"Cannot change total training epochs from {saved['epochs']} to {target} "
                         f"when resuming; start a new experiment name: {run_dir}")
    state = checkpoint_metadata(checkpoint)
    if (not isinstance(state, dict) or not state.get("model_state_dict")
            or int(state.get("epoch", 0)) < target):
        return None
    recorded = (state.get("effective_config") or {}).get("train") or {}
    if (recorded.get("model_name") != name or recorded.get("seed") != seed
            or recorded.get("epochs") != target):
        raise ValueError(f"Completed checkpoint identity mismatch: {checkpoint}")
    if args.batch_size is not None and int(saved["batch_size"]) != args.batch_size:
        raise ValueError(f"Completed run used batch_size={saved['batch_size']}; "
                         f"cannot relabel it as batch_size={args.batch_size}: {run_dir}")
    if args.skip_test:
        return []
    commands = []
    for kind in ("best", "last"):
        weights = run_dir / f"{name}_{kind}.pth"
        report_path = run_dir / f"test_results_{kind}.json"
        if not weights.is_file():
            raise ValueError(f"Completed run is missing its {kind} checkpoint: {weights}")
        fill_missing = getattr(args, "fill_missing", False) is True
        supplement = run_dir / f"test_results_{kind}_fill_missing.json"
        candidates = [report_path, supplement] if fill_missing else [report_path]
        weight_hash = None
        valid = False
        for candidate in candidates:
            try:
                report = json.loads(candidate.read_text(encoding="utf-8")) if candidate.is_file() else {}
            except json.JSONDecodeError:
                report = {}
            if not isinstance(report, dict):
                report = {}
            evaluation = report.get("evaluation_protocol") or {}
            valid = (candidate.with_suffix(".txt").is_file() and report.get("metric_version") == METRIC_VERSION
                     and report.get("method") == name and report.get("dataset") == dataset
                     and report.get("seed") == seed and report.get("checkpoint_type") == kind
                     and int(report.get("test_samples") or 0) > 0
                     and evaluation.get("hd95_empty_policy") == full["test"].get("hd95_empty_policy", "exclude")
                     and evaluation.get("threshold") == full["test"].get("threshold", .5))
            if valid:
                if weight_hash is None:
                    if fill_missing:
                        print(f"  [SHA256] Reading {weights} "
                              f"({weights.stat().st_size / 1024**3:.2f} GiB)", flush=True)
                    weight_hash = file_sha256(weights)
                valid = report.get("checkpoint_sha256") == weight_hash
            if valid:
                report_path = candidate
                break
        if not valid and fill_missing:
            report_path = supplement
        if report_paths is not None:
            report_paths[kind] = str(report_path)
        if not valid:
            test_args = copy.copy(args)
            test_args.action, test_args.resume = "test", False
            test_args.epochs, test_args.skip_test, test_args.ablation = None, False, None
            command = build_command(config, model, device, test_args, seed)
            suffix = "_fill_missing" if fill_missing else ""
            for flag, value in (("--model", str(weights)), ("--result-name", report_path.with_suffix(".txt").name),
                                ("--sample-metrics-name", f"sample_metrics_{kind}{suffix}.csv"),
                                ("--prediction-dir-name", f"validation_{kind}{suffix}")):
                command[command.index(flag) + 1] = value
            commands.append(command)
    return commands


def fill_missing_plan(config, model, device, args, seed):
    """Reuse complete original runs; train gaps only in the new experiment group."""
    from configs import load_dataset_config

    full = load_dataset_config(config, PROJECT_ROOT, model)
    name, dataset = full["train"]["model_name"], full["name"]
    requested = copy.deepcopy(full["train"])
    for key in ("epochs", "batch_size"):
        value = getattr(args, key, None)
        if value is not None:
            requested[key] = value
    plan = {"config": config, "model": name, "dataset": dataset, "seed": seed,
            "new_training_epochs": int(requested["epochs"]), "ignored_sources": []}
    target = args.output_root / name / dataset / f"{args.experiment_name}_seed{seed}"
    current_args = copy.copy(args)
    current_args.resume = True
    paths = {}
    existing = completed_training_commands(config, model, device, current_args, seed,
                                            report_paths=paths) if target.is_dir() else None
    if existing is not None:
        plan.update(action="test_only" if existing else "reuse", source_run=str(target),
                    training_epochs=int(requested["epochs"]), reports=paths, commands=existing)
        return plan
    if target.is_dir():
        cfg_path = target / "run_config.json"
        if not cfg_path.is_file() and any(target.glob("*.pth")):
            raise ValueError(f"Checkpoint exists without run configuration: {target}")
        if cfg_path.is_file():
            saved = json.loads(cfg_path.read_text(encoding="utf-8"))
            if saved.get("model_name") != name or saved.get("seed") != seed:
                raise ValueError(f"Run identity mismatch: {cfg_path}")
            if int(saved["epochs"]) != int(requested["epochs"]):
                raise ValueError(f"New fill-missing run has a different epoch budget: {target}")
    for group in args.reuse_experiments:
        if group == args.experiment_name:
            continue
        folder = PROJECT_ROOT / "saved_models" / name / dataset / f"{group}_seed{seed}"
        cfg_path = folder / "run_config.json"
        if not cfg_path.is_file():
            continue
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError(f"Invalid saved run config: {cfg_path}")
        keys = ("in_channels", "out_channels", "resize", "crop", "normalize", "validation",
                "optimizer", "scheduler", "loss", "augmentation", "deterministic", "drop_last")
        differing = [key for key in keys if saved.get(key) != requested.get(key)]
        if name.startswith("linkan"):
            differing.extend(key for key in ("architecture", "stage_channels", "norm_type")
                             if saved.get(key) != requested.get(key))
        if Path(saved.get("data_root", "")).resolve() != Path(requested["data_root"]).resolve():
            differing.append("data_root")
        if differing:
            plan["ignored_sources"].append({"run": str(folder), "different_settings": differing})
            continue
        reference = copy.copy(args)
        reference.output_root = PROJECT_ROOT / "saved_models"
        reference.resume, reference.experiment_name = True, group
        # Keep the old budget and batch size; never relabel old weights as a new run.
        reference.epochs, reference.batch_size = None, None
        paths = {}
        commands = completed_training_commands(config, model, device, reference, seed,
                                               report_paths=paths)
        if commands is not None:
            plan.update(action="test_only" if commands else "reuse", source_run=str(folder),
                        training_epochs=int(saved["epochs"]), reports=paths, commands=commands)
            return plan
    plan.update(action="resume" if target.is_dir() else "train", source_run=str(target),
                training_epochs=int(requested["epochs"]),
                reports={kind: str(target / f"test_results_{kind}.json") for kind in ("best", "last")},
                commands=[build_command(config, model, device, current_args, seed)])
    return plan


def write_fill_missing_manifest(args, plans, outcomes=()):
    counts = collections.Counter(plan["action"] for plan in plans.values())
    budgets = {}
    for plan in plans.values():
        if "training_epochs" in plan:
            budgets.setdefault((plan["model"], plan["dataset"]), set()).add(plan["training_epochs"])
    path = PROJECT_ROOT / "outputs" / f"{args.experiment_name}_fill_missing_manifest.json"
    write_json(path, {"experiment_name": args.experiment_name, "seeds": args.seeds,
                     "created_utc": datetime.now(timezone.utc).isoformat(),
                     "reuse_experiments": args.reuse_experiments, "counts": dict(counts),
                     "mixed_epoch_groups": [{"model": key[0], "dataset": key[1], "epochs": sorted(values)}
                                            for key, values in budgets.items() if len(values) > 1],
                     "jobs": list(plans.values()), "outcomes": list(outcomes),
                     "note": "Original runs retain their recorded epochs and paths. Mixed budgets are not a uniform 100-epoch statistical cohort."})
    return path


def execute_jobs(jobs, devices, args):
    """A device has one persistent worker; failed jobs never look successful."""
    pending = Queue()
    for job in jobs:
        pending.put(job)
    stopped, lock = Event(), Lock()
    outcomes = []

    def worker(device):
        while True:
            with lock:
                if stopped.is_set():
                    return
                try:
                    config, model, seed = pending.get_nowait()
                except Empty:
                    return
            try:
                if getattr(args, "fill_missing", False):
                    plan = args.fill_missing_plans[(config, model, seed)]
                    if plan.get("error"):
                        raise ValueError(plan["error"])
                    with lock:
                        print(f"[Fill missing: {plan['action']}] {config}/{model}/seed{seed}; "
                              f"source={plan['source_run']}; epochs={plan['training_epochs']}", flush=True)
                    commands = [list(command) for command in plan["commands"]]
                    for command in commands:
                        command[command.index("--device") + 1] = device
                else:
                    commands = completed_training_commands(config, model, device, args, seed)
                if commands is not None and not getattr(args, "fill_missing", False):
                    with lock:
                        print(f"[Skip completed training] {config}/{model}/seed{seed}; "
                              f"pending tests={len(commands)}", flush=True)
                elif commands is None:
                    commands = [build_command(config, model, device, args, seed)]
                code = 0
                for command in commands:
                    with lock:
                        print(subprocess.list2cmdline(command), flush=True)
                    code = subprocess.run(command, cwd=PROJECT_ROOT).returncode
                    if code:
                        break
            except (OSError, ValueError, RuntimeError, TypeError) as exc:
                print(f"Failed {config}/{model}/seed{seed} on {device}: {exc}", flush=True)
                code = 1
            with lock:
                outcomes.append((config, model, seed, device, code))
                if code and not args.continue_on_error:
                    # Already running jobs finish; no new jobs are started.
                    stopped.set()

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(worker, device) for device in devices]
        for future in futures:
            future.result()
    return outcomes, pending.qsize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "test", "check"))
    parser.add_argument("--configs", "--datasets", nargs="+", required=True,
                        help="Dataset names or YAML paths in configs/.")
    parser.add_argument("--models", nargs="+", help="Model names, all, or paper (20 selected methods; 100 epochs, seeds 42/43, batch 4).")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT,
                        help="Run root shared by train, resume and named tests; default: outputs.")
    parser.add_argument("--ablation", help="CVC/GlaS LINKAN variant; applies to train/check.")
    parser.add_argument("--seeds", nargs="+", type=int, help="Independent training seeds, e.g. 42 43 44.")
    parser.add_argument("--experiment-name", help="Group prefix; named runs are <prefix>_seed<seed>.")
    parser.add_argument("--resume", action="store_true", help="train: resume existing named runs and start missing runs.")
    parser.add_argument("--fill-missing", action="store_true",
                        help="Keep complete original runs, supplement missing tests, and train only gaps in the new group.")
    parser.add_argument("--reuse-experiments", nargs="+", default=list(REUSE_EXPERIMENTS),
                        help="Ordered original experiment prefixes to reuse with --fill-missing.")
    parser.add_argument("--resume-source-policy", choices=("strict", "checkpoint"), default="strict",
                        help="checkpoint: explicitly migrate compatible checkpoint state to the current source.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--device", default="cuda")
    group.add_argument("--devices", nargs="+", help="One independent experiment at a time on each GPU.")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--epochs", type=int, help="Training epoch override.")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--sample-only", action="store_true", help="check: decode first real sample per split.")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--no-outcomes-json", action="store_true",
                        help="Report batch failures in the terminal without writing an outcomes JSON.")
    args = parser.parse_args()
    args.output_root = args.output_root.expanduser().resolve()
    if args.models == ["paper"]:
        if args.action == "train":
            args.epochs = PAPER_EPOCHS if args.epochs is None else args.epochs
        if args.action in {"train", "check"} and args.batch_size is None:
            args.batch_size = PAPER_BATCH_SIZE
        if args.action in {"train", "test"}:
            if args.seeds is None:
                args.seeds = list(PAPER_SEEDS)
            if len(args.seeds) not in {2, 3} or len(set(args.seeds)) != len(args.seeds):
                parser.error("The paper protocol requires two or three distinct independent training seeds")
            if args.experiment_name is None:
                epochs = args.epochs if args.action == "train" else PAPER_EPOCHS
                args.experiment_name = f"paper_{epochs}e_{len(args.seeds)}seeds_{PAPER_VERSION}"
    if args.ablation and args.action == "test":
        parser.error("test restores the checkpoint's saved configuration; omit --ablation")
    if args.seeds is not None:
        if args.action == "check" or not args.experiment_name:
            parser.error("--seeds requires --experiment-name and train/test action")
        if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
            parser.error("--seeds must be distinct integers in [0, 2**32)")
    if args.experiment_name and (not args.seeds or Path(args.experiment_name).name != args.experiment_name
                                 or any(char in args.experiment_name for char in "\\/:*")
                                 or args.experiment_name in {".", ".."}):
        parser.error("--experiment-name must be a single directory name and requires --seeds")
    if args.resume and (args.action != "train" or not args.experiment_name):
        parser.error("--resume requires named training runs")
    if args.resume_source_policy != "strict" and not (args.resume or args.fill_missing):
        parser.error("--resume-source-policy checkpoint requires --resume or --fill-missing")
    if args.fill_missing and (args.action != "train" or not args.experiment_name or not args.seeds or args.ablation):
        parser.error("--fill-missing requires named, seeded training without --ablation")
    if any(not group or group in {".", ".."} or any(c in group for c in "\\/:*?\"<>|")
           for group in args.reuse_experiments):
        parser.error("Reuse experiment prefixes must be single directory names")
    if args.action != "train" and (args.epochs is not None or args.skip_test):
        parser.error("--epochs and --skip-test apply only to training")
    if args.sample_only and args.action != "check":
        parser.error("--sample-only applies only to check")
    if args.action == "check" and args.num_workers is not None:
        parser.error("check uses zero data-loader workers; omit --num-workers")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    devices = ["cuda:0" if value == "cuda" else value for value in (args.devices or [args.device])]
    if len(set(devices)) != len(devices):
        parser.error("--devices must not repeat a device")
    try:
        models = resolve_models(args.models)
    except ValueError as exc:
        parser.error(str(exc))
    if len(set(args.configs)) != len(args.configs):
        parser.error("--configs must not repeat a dataset")
    if not args.dry_run:
        print(f"[Python] {sys.executable}", flush=True)
        try:
            import torch
        except (ImportError, OSError) as exc:
            parser.error(f"PyTorch is unavailable in {sys.executable}: {exc}. "
                         "Complete scripts/install_ours.sh before dispatching model jobs.")
    jobs = [(config, model, seed) for config in args.configs for model in models for seed in args.seeds or [None]]
    if args.fill_missing:
        args.fill_missing_plans = {}
        print(f"[Fill missing scan] Checking {len(jobs)} combinations before starting GPU jobs. "
              "Existing checkpoint hashes require disk reads.", flush=True)
        for index, job in enumerate(jobs):
            label = f"[Scan {index + 1}/{len(jobs)}] {job[0]}/{job[1]}/seed{job[2]}"
            print(f"{label}: checking...", flush=True)
            started = monotonic()
            try:
                plan = fill_missing_plan(*job[:2], devices[index % len(devices)], args, job[2])
            except (OSError, ValueError, RuntimeError, TypeError, EOFError) as exc:
                plan = {"config": job[0], "model": job[1], "seed": job[2],
                        "action": "error", "error": str(exc), "commands": []}
            args.fill_missing_plans[job] = plan
            detail = f"error={plan['error']}" if plan.get("error") else f"epochs={plan['training_epochs']}"
            print(f"{label}: {plan['action']}; {detail}; {monotonic() - started:.1f}s", flush=True)
        manifest = write_fill_missing_manifest(args, args.fill_missing_plans)
        counts = collections.Counter(p["action"] for p in args.fill_missing_plans.values())
        print(f"[Fill missing plan] {dict(counts)}; manifest={manifest}", flush=True)
    if args.dry_run:
        for index, (config, model, seed) in enumerate(jobs):
            device = devices[index % len(devices)]
            if args.fill_missing:
                plan = args.fill_missing_plans[(config, model, seed)]
                print(f"[Fill missing: {plan['action']}] {config}/{model}/seed{seed}; "
                      f"source={plan.get('source_run')}; epochs={plan.get('training_epochs')}; "
                      f"error={plan.get('error')}")
                for command in plan["commands"]:
                    print(subprocess.list2cmdline(command))
                continue
            commands = completed_training_commands(config, model, device, args, seed)
            if commands is None:
                commands = [build_command(config, model, device, args, seed)]
            else:
                print(f"[Skip completed training] {config}/{model}/seed{seed}; pending tests={len(commands)}")
            for command in commands:
                print(subprocess.list2cmdline(command))
        if args.fill_missing and any(p.get("error") for p in args.fill_missing_plans.values()):
            raise SystemExit("Fill-missing plan contains errors; inspect its manifest")
        return
    outcomes, skipped = execute_jobs(jobs, devices, args)
    if not args.no_outcomes_json:
        outcome_path = args.output_root / f"{args.experiment_name or 'experiments'}_{args.action}_outcomes.json"
        completed = {(item[0], item[1], item[2]) for item in outcomes}
        write_json(outcome_path, {
            "action": args.action, "experiment_name": args.experiment_name,
            "output_root": str(args.output_root), "epochs": args.epochs, "seeds": args.seeds,
            "outcomes": [dict(zip(("config", "model", "seed", "device", "returncode"), item))
                         for item in outcomes],
            "not_started": [dict(zip(("config", "model", "seed"), job))
                            for job in jobs if job not in completed],
        })
        print(f"Run outcomes: {outcome_path}", flush=True)
    if args.fill_missing:
        write_fill_missing_manifest(args, args.fill_missing_plans, outcomes)
    failures = [outcome for outcome in outcomes if outcome[-1]]
    if failures:
        raise SystemExit(f"Failed experiments: {failures}; jobs not started: {skipped}")


if __name__ == "__main__":
    main()
