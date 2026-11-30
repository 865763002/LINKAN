"""Resume an unchanged training source snapshot after unrelated models were added.

The training implementation stays in src/trainer.py. This launcher only selects an
audited source manifest; it never ignores modifications to recorded files.
"""

import argparse
import copy
import hashlib
import inspect
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_dataset_config
from src.utils.experiment import DEFAULT_OUTPUT_ROOT
from src import trainer as train


def compatible_source_snapshot(reference, current, active_files=()):
    """Keep the original manifest only if its complete contents still match."""
    if reference.get("source_sha256") == current.get("source_sha256"):
        return copy.deepcopy(current)
    old_files, new_files = reference.get("files"), current.get("files")
    if not old_files or not new_files:
        raise ValueError("Resume source differs and has no complete file manifest; use the archived source")
    expected = hashlib.sha256("".join(old_files.values()).encode("ascii")).hexdigest()
    if expected != reference.get("source_sha256"):
        raise ValueError("Resume source manifest does not match its saved hash; keep the original run metadata")
    missing = sorted(set(old_files) - set(new_files))
    changed = sorted(name for name in old_files.keys() & new_files.keys()
                     if old_files[name] != new_files[name])
    if missing or changed:
        raise ValueError(f"Resume source differs from the original run; changed={changed}; missing={missing}. "
                         "Use its archived source or start a new run")
    added = sorted(set(new_files) - set(old_files))
    unsupported = [name for name in added if not name.startswith("src/models/")]
    unrecorded_active = sorted(set(active_files) - set(old_files))
    if unsupported or unrecorded_active:
        raise ValueError(f"Resume source adds active/unverified code; active={unrecorded_active}; "
                         f"unsupported={unsupported}. Use a new run")
    # The canonical hash and files remain an exact pair. The complete current
    # repository and the launcher itself are recorded separately, not hidden.
    version = {key: copy.deepcopy(reference[key]) for key in ("framework", "source_sha256", "files")
               if key in reference}
    version["repository_snapshot"] = copy.deepcopy(current)
    version["source_compatibility"] = {
        "policy": "all_recorded_files_unchanged",
        "added_unused_files": added,
        "active_model_files": sorted(set(active_files)),
        "launcher": "scripts/resume_train.py",
        "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    return version


def find_source_reference(run_dir, experiment_root=None, current=None, active_files=()):
    """Prefer this run, then another run of the exact same experiment group."""
    own = run_dir / "run_config.json"
    if own.is_file():
        return own
    prefix, marker, seed = run_dir.name.rpartition("_seed")
    if not marker or not seed.isdigit():
        return None
    candidates = []
    if run_dir.parent.is_dir():
        for sibling in sorted(run_dir.parent.iterdir()):
            suffix = sibling.name.removeprefix(prefix + "_seed")
            if (sibling.name.startswith(prefix + "_seed") and suffix.isdigit()
                    and (sibling / "run_config.json").is_file()):
                candidates.append(sibling / "run_config.json")
    if experiment_root is not None and experiment_root.is_dir():
        for candidate in sorted(experiment_root.glob("*/*/*/run_config.json")):
            other_prefix, _, other_seed = candidate.parent.name.rpartition("_seed")
            if other_prefix == prefix and other_seed.isdigit():
                candidates.append(candidate)
    for candidate in dict.fromkeys(candidates):
        if current is None:
            return candidate
        try:
            saved = json.loads(candidate.read_text(encoding="utf-8"))
            reference = (saved.get("_run_metadata") or {}).get("model_version") or {}
            compatible_source_snapshot(reference, current, active_files)
        except (OSError, ValueError):
            continue
        return candidate
    return None


def active_model_files(model):
    result = set()
    for module in model.modules():
        try:
            filename = inspect.getsourcefile(type(module))
        except (TypeError, OSError):
            continue
        if filename:
            path = Path(filename).resolve()
            if path.is_relative_to(PROJECT_ROOT):
                result.add(path.relative_to(PROJECT_ROOT).as_posix())
    return result


def main():
    arguments = sys.argv[1:]
    if "--help" in arguments or "-h" in arguments:
        return train.main()
    # Leave the training --resume flag for the full parser.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-name")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--resume-source-policy", choices=("strict", "checkpoint"), default="strict")
    options, _ = parser.parse_known_args(arguments)
    if options.resume_source_policy == "checkpoint":
        return train.main()
    full = load_dataset_config(options.config, PROJECT_ROOT, options.model_name)
    output_root = options.output_root.expanduser().resolve()
    run_dir = (output_root / full["train"]["model_name"]
               / full["name"] / options.run_name)
    reference_path = find_source_reference(run_dir, output_root)
    if reference_path is None:
        return train.main()
    saved = json.loads(reference_path.read_text(encoding="utf-8"))
    reference = (saved.get("_run_metadata") or {}).get("model_version") or {}
    if not reference.get("source_sha256"):
        return train.main()
    original_version, original_builder = train.model_version, train.build_model
    active_files = set()

    def build_and_record(*args, **kwargs):
        model = original_builder(*args, **kwargs)
        active_files.update(active_model_files(model))
        return model

    def audited_version(project_root):
        current = original_version(project_root)
        selected_path, selected_reference = reference_path, reference
        if not (run_dir / "run_config.json").is_file():
            selected_path = find_source_reference(
                run_dir, output_root, current=current, active_files=active_files)
            if selected_path is None:
                if any((run_dir / f"{full['train']['model_name']}_{kind}.pth").is_file()
                       for kind in ("best", "last", "resume")):
                    raise ValueError(f"Checkpoint exists without compatible source metadata: {run_dir}")
                print("[Resume source] No compatible historical source snapshot; "
                      "new run records the current source version.", flush=True)
                return current
            selected = json.loads(selected_path.read_text(encoding="utf-8"))
            selected_reference = selected["_run_metadata"]["model_version"]
        version = compatible_source_snapshot(selected_reference, current, active_files)
        audit = version.get("source_compatibility")
        if audit:
            audit["reference_run_config"] = str(selected_path)
            print(f"[Resume source] All recorded files match; "
                  f"{len(audit['added_unused_files'])} added unused model files. "
                  f"Source snapshot: {selected_path}", flush=True)
        return version

    # Only provenance collection is wrapped. Model construction delegates to
    # the original factory, and all training/checkpoint/data checks stay intact.
    train.model_version, train.build_model = audited_version, build_and_record
    try:
        return train.main()
    finally:
        train.model_version, train.build_model = original_version, original_builder


if __name__ == "__main__":
    main()
