import argparse
import copy
import csv
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np
import torch
from thop import profile
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs import MAIN_MODEL_NAME, get_legacy_spatial_config, load_dataset_config
from src import PROJECT_ROOT
from src.data.dataset import SalObjDataset, collect_paired_dirs
from src.utils.experiment import DEFAULT_OUTPUT_ROOT, file_sha256, paired_data_signature, write_json
from src.data.generalization import EXTERNAL_DATASETS, load_external_pairs, source_evaluation_protocol
from src.utils.metrics import EMPTY_POLICIES, METRIC_VERSION, _hd95_safe, metric_spacing_from_cfg, summarize_hd95
from src.models import build_model
from src.models.common import model_architecture_contract, model_input_contract
from src.models.factory import LEGACY_GUIDED_MODEL_NAME, _canonical_name, is_linkan_model
from src.trainer import make_transform


def make_test_transform(cfg):
    return make_transform(cfg, train=False)


def normalize_eval_spatial_config(cfg):
    resize = cfg["resize"]
    height, width = resize if isinstance(resize, (list, tuple)) else (resize, resize)
    crop = cfg.get("crop")
    if not crop:
        return cfg
    crop_height, crop_width = crop if isinstance(crop, (list, tuple)) else (crop, crop)
    if int(crop_height) > int(height) or int(crop_width) > int(width):
        print(
            "[Compatibility] Evaluation crop exceeds resized image; disabling crop: "
            f"resize={resize}, crop={crop}"
        )
        cfg["crop"] = None
    return cfg


def find_checkpoint(model_arg, model_name, dataset_name, output_root=None):
    if model_arg:
        path = Path(model_arg)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    bases = (
        Path(output_root or DEFAULT_OUTPUT_ROOT) / model_name / dataset_name,
        PROJECT_ROOT / "outputs" / "saved_models" / model_name / dataset_name,
        Path("saved_models") / model_name / dataset_name,
    )
    for base in bases:
        candidates = sorted(base.glob(f"*/checkpoints/{model_name}_best.pth"))
        candidates.extend(sorted(base.glob(f"*/{model_name}_best.pth")))
        if candidates:
            return max(candidates, key=lambda path: path.stat().st_mtime_ns)
    raise FileNotFoundError(f"No {model_name}_best.pth found for {dataset_name}")


def infer_model_name(model_path):
    stem = model_path.stem
    for marker in ("_best", "_latest", "_final", "_last", "_epoch_"):
        if marker in stem:
            name = stem.split(marker, 1)[0]
            return MAIN_MODEL_NAME if name == LEGACY_GUIDED_MODEL_NAME else name
    return None


def run_directory_from_checkpoint(model_path):
    """Locate the run for flat results and historical checkpoints."""
    return model_path.parent.parent if model_path.parent.name == "checkpoints" else model_path.parent


def reports_directory_from_checkpoint(model_path):
    run_dir = run_directory_from_checkpoint(model_path)
    reports_dir = run_dir / "reports"
    return reports_dir if reports_dir.is_dir() else run_dir


def load_state(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict):
        for key in ("model", "model_state_dict", "state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint: {type(checkpoint).__name__}")
    if checkpoint and all(str(key).startswith("module.") for key in checkpoint):
        checkpoint = {str(key)[7:]: value for key, value in checkpoint.items()}
    return checkpoint


def infer_legacy_swin_config(state):
    """Recover image/window sizes stored implicitly in legacy Swin-Unet buffers."""
    table = next(
        (
            value
            for key, value in state.items()
            if str(key).endswith(
                "swin_unet.layers.0.blocks.0.attn.relative_position_bias_table"
            )
        ),
        None,
    )
    mask = next(
        (
            value
            for key, value in state.items()
            if str(key).endswith("swin_unet.layers.0.blocks.1.attn_mask")
        ),
        None,
    )
    if table is None or mask is None or table.ndim < 1 or mask.ndim < 1:
        return {}

    relative_side = math.isqrt(int(table.shape[0]))
    window_size = (relative_side + 1) // 2
    window_grid = math.isqrt(int(mask.shape[0]))
    if (
        relative_side * relative_side != int(table.shape[0])
        or relative_side != 2 * window_size - 1
        or window_grid * window_grid != int(mask.shape[0])
    ):
        return {}

    # Stage 0 operates after the 4x4 patch embedding.
    image_size = window_grid * window_size * 4
    return {
        "swin_img_size": image_size,
        "swin_window_size": window_size,
    }


def _replace_model_prefix_depth(state, strip_depth, add_depth):
    prefix = "model."
    remapped = {}
    for key, value in state.items():
        key = str(key)
        for _ in range(strip_depth):
            if not key.startswith(prefix):
                return None
            key = key[len(prefix):]
        remapped[prefix * add_depth + key] = value
    return remapped


def align_state_dict_to_model(state, model):
    """Align historical wrapper prefixes without accepting partial checkpoints."""
    target = model.state_dict()
    target_keys = set(target)
    best = None
    best_score = (-1, -1)
    for strip_depth in range(4):
        for add_depth in range(4):
            candidate = _replace_model_prefix_depth(state, strip_depth, add_depth)
            if candidate is None:
                continue
            candidate_keys = set(candidate)
            common = target_keys & candidate_keys
            shape_matches = sum(
                tuple(candidate[key].shape) == tuple(target[key].shape)
                for key in common
            )
            score = (shape_matches, len(common))
            if score > best_score:
                best = (candidate, strip_depth, add_depth)
                best_score = score
            if candidate_keys == target_keys and shape_matches == len(target_keys):
                if strip_depth or add_depth:
                    print(
                        "[Compatibility] Aligned checkpoint wrapper prefix: "
                        f"strip model. x{strip_depth}, add model. x{add_depth}"
                    )
                return candidate

    candidate, strip_depth, add_depth = best
    candidate_keys = set(candidate)
    missing = sorted(target_keys - candidate_keys)
    unexpected = sorted(candidate_keys - target_keys)
    shape_mismatches = sorted(
        key for key in target_keys & candidate_keys
        if tuple(candidate[key].shape) != tuple(target[key].shape)
    )

    def preview(values):
        shown = ", ".join(values[:5])
        return shown + (", ..." if len(values) > 5 else "")

    raise RuntimeError(
        "Checkpoint architecture is incompatible after safe prefix alignment. "
        "Use the decoder type and PBSF configuration from the original run. "
        f"Best prefix mapping: strip model. x{strip_depth}, add model. x{add_depth}; "
        f"missing={len(missing)} [{preview(missing)}]; "
        f"unexpected={len(unexpected)} [{preview(unexpected)}]; "
        f"shape_mismatches={len(shape_mismatches)} [{preview(shape_mismatches)}]."
    )


def load_run_config(model_path):
    path = reports_directory_from_checkpoint(model_path) / "run_config.json"
    try:
        checkpoint = torch.load(model_path, map_location="meta", weights_only=False, mmap=True)
    except RuntimeError as exc:
        if "mmap" not in str(exc).lower():
            raise
        checkpoint = torch.load(model_path, map_location="meta", weights_only=False)
    effective = checkpoint.get("effective_config", {}) if isinstance(checkpoint, dict) else {}
    if path.is_file():
        with open(path, "r", encoding="utf-8") as stream:
            config = json.load(stream)
    else:
        config = effective.get("train")
        if config is None:
            return None
        config = dict(config)
        config.setdefault("_run_metadata", {"dataset_name": effective.get("dataset_name"),
                                             "test": effective.get("test"),
                                             "data_signatures": effective.get("data_signatures"),
                                             "model_version": checkpoint.get("model_version")})
    if not isinstance(config, dict):
        raise ValueError(f"Invalid run config: {path}")
    if isinstance(checkpoint, dict) and checkpoint.get("model_version"):
        # A best checkpoint may predate a source migration. Attribute it to
        # its own training version, not the newer adjacent run_config.json.
        metadata = dict(config.get("_run_metadata") or {})
        metadata["model_version"] = checkpoint["model_version"]
        if effective.get("data_signatures"):
            metadata["data_signatures"] = effective["data_signatures"]
        config["_run_metadata"] = metadata
        checkpoint_config = effective.get("train") or {}
        for key in ("epochs", "batch_size", "validation", "optimizer", "scheduler",
                    "loss", "augmentation", "deterministic", "drop_last"):
            if key in checkpoint_config:
                config[key] = checkpoint_config[key]
    if isinstance(checkpoint, dict) and "epoch" in checkpoint:
        config["checkpoint_epoch"] = config["epoch"] = checkpoint["epoch"]
    if is_linkan_model(config.get("model_name", "")):
        config.setdefault("linkan_encoder_type", "legacy")
        config.setdefault("architecture", {})
        if config["linkan_encoder_type"] == "legacy":
            config.setdefault("stage_channels", None)
    return config


def sample_hd95(pred, target, spacing, empty_policy="exclude"):
    """Compute one exact HD95 value with the project-wide empty-mask policy."""
    return float(_hd95_safe(pred.astype(bool), target.astype(bool), spacing=spacing, empty_policy=empty_policy))


def infer_checkpoint_epoch(saved_cfg, checkpoint_type):
    if not isinstance(saved_cfg, dict):
        return ""
    candidates = []
    if checkpoint_type == "best":
        candidates.extend(("best_epoch", "checkpoint_best_epoch"))
    elif checkpoint_type == "last":
        candidates.extend(("last_epoch", "epoch", "epochs"))
    candidates.extend(("checkpoint_epoch", "epoch"))
    for key in candidates:
        value = saved_cfg.get(key)
        if value is not None:
            return value
    return ""


def infer_checkpoint_type(path):
    name = path.name.lower()
    if "best" in name:
        return "best"
    if any(token in name for token in ("last", "latest", "final")):
        return "last"
    return ""


def batch_overlap_metrics(predictions, targets):
    """Vectorized per-sample Dice and IoU with the original metric definition."""
    pred_bool = predictions.astype(bool, copy=False)
    target_bool = targets.astype(bool, copy=False)
    reduce_axes = tuple(range(1, pred_bool.ndim))
    intersection = np.logical_and(pred_bool, target_bool).sum(axis=reduce_axes)
    pred_sum = pred_bool.sum(axis=reduce_axes)
    target_sum = target_bool.sum(axis=reduce_axes)
    eps = 1e-6
    dice = (2.0 * intersection + eps) / (pred_sum + target_sum + eps)
    iou = (intersection + eps) / (pred_sum + target_sum - intersection + eps)
    return dice.astype(np.float64, copy=False), iou.astype(np.float64, copy=False)


def default_hd95_workers():
    """Use bounded CPU parallelism to avoid exhausting shared test machines."""
    available = os.cpu_count() or 1
    return max(1, min(8, available - 1 if available > 1 else 1))


def primary_logits(output):
    if torch.is_tensor(output):
        return output
    if isinstance(output, dict):
        for key in ("out", "main", "seg"):
            if key in output:
                return primary_logits(output[key])
    if isinstance(output, (list, tuple)) and output:
        return primary_logits(output[0])
    raise TypeError(f"Unsupported model output: {type(output).__name__}")


def model_profile(model, cfg, device):
    input_size = cfg.get("crop") or cfg["resize"]
    height, width = input_size if isinstance(input_size, (list, tuple)) else (input_size, input_size)
    dummy = torch.randn(1, 3, int(height), int(width), device=device)
    params = sum(parameter.numel() for parameter in model.parameters())
    macs = 0.0
    profile_model_copy = None
    try:
        # THOP can leak hooks when a module instance is registered under multiple
        # parents (GMS reuses PReLU modules). Profile a disposable copy so leaked
        # hooks cannot affect the real model's timing or evaluation forwards.
        profile_model_copy = copy.deepcopy(model)
        macs, _ = profile(profile_model_copy, inputs=(dummy,), verbose=False)
    except Exception as exc:
        print(f"[Profile warning] THOP failed; FLOPs will be recorded as 0: {exc}")
    finally:
        del profile_model_copy

    for _ in range(10):
        model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(50):
        model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / 50.0
    return params / 1e6, 2.0 * macs / 1e9, elapsed_ms, f"1x3x{int(height)}x{int(width)}"


def diagnostic_outlier_summary(rows, outlier_percent=20.0):
    """Detect two-sided Dice deviations from the median for diagnostics only."""
    if not 0 < outlier_percent <= 100:
        raise ValueError("Diagnostic deviation percent must be in (0, 100]")
    if any(not np.isfinite(row["dice"]) or not 0 <= row["dice"] <= 1 for row in rows):
        raise ValueError("Diagnostic selection requires finite per-sample Dice in [0, 1]")
    center = float(np.median([row["dice"] for row in rows])) if rows else None
    # A zero median has no meaningful relative-percent reference. Keep all
    # samples rather than incorrectly flagging the few successful predictions.
    lower = center * (1 - outlier_percent / 100) if center else None
    upper = min(1.0, center * (1 + outlier_percent / 100)) if center else None
    kept, excluded = [], []
    for row in rows:
        below = lower is not None and row["dice"] < lower - 1e-12
        above = upper is not None and row["dice"] > upper + 1e-12
        if below or above:
            excluded.append({"sample_index": row["sample_index"], "image_name": row["image_name"],
                             "dice": row["dice"], "reason": "below_range" if below else "above_range",
                             "relative_deviation_percent": 100 * (row["dice"] - center) / center})
        else:
            kept.append(row)
    metrics = None
    if kept:
        metrics = {
            "dice": float(np.mean([row["dice"] for row in kept])),
            "iou": float(np.mean([row["iou"] for row in kept])),
            **summarize_hd95([row["hd95"] for row in kept], [row["pred_empty"] for row in kept],
                            [row["gt_empty"] for row in kept]),
            "hd95_diagonal": float(np.mean([row["hd95_diagonal"] for row in kept])),
        }
    return {"purpose": "posthoc_diagnostic_only", "method": "relative_deviation_from_median_dice",
            "outlier_percent": outlier_percent, "median_dice": center, "lower_bound": lower, "upper_bound": upper,
            "status": "applied" if center else "zero_median_no_filter" if rows else "empty_input",
            "total_samples": len(rows), "retained_samples": len(kept), "excluded_count": len(excluded),
            "excluded_samples": excluded, "metrics": metrics}


def build_parser():
    parser = argparse.ArgumentParser(description="Segmentation evaluation")
    parser.add_argument("--config", default="brisc")
    parser.add_argument("--model-name")
    parser.add_argument("--checkpoint", "--model", "-m", dest="model",
                        help="Path to a trained checkpoint.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--external-dataset", choices=EXTERNAL_DATASETS,
                        help="Evaluate explicit CVC weights on a prepared external cohort.")
    parser.add_argument("--external-data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--report-dir", type=Path, help="Save reports and predictions in this directory.")
    parser.add_argument("--expected-training-epochs", type=int,
                        help="In external evaluation require this recorded CVC training budget.")
    parser.add_argument("--hd95-empty-policy", choices=EMPTY_POLICIES,
                        help="Empty-mask protocol; default from YAML (exclude).")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size-test", type=int)
    parser.add_argument("--diagnostic-outlier-percent", type=float, default=20.0,
                        help="Auto-detect Dice deviations from the median (default: 20 percent; 0 disables).")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Override test DataLoader workers; use 0 for Windows compatibility.",
    )
    parser.add_argument(
        "--hd95-workers",
        type=int,
        default=default_hd95_workers(),
        help="Number of CPU threads used for exact per-image HD95 (default: up to 8).",
    )
    parser.add_argument("--max-saved-predictions", type=int, default=20)
    parser.add_argument(
        "--save-all-predictions",
        action="store_true",
        help="Save one binary prediction PNG for every test sample.",
    )
    parser.add_argument("--result-name", default="test_results.txt")
    parser.add_argument("--prediction-dir-name", default="validation")
    parser.add_argument(
        "--sample-metrics-name",
        default=None,
        help="Optional CSV filename for per-image Dice/IoU/HD95 and empty-mask diagnostics.",
    )
    parser.add_argument(
        "--legacy-spatial",
        choices=("auto", "on", "off"),
        default="off",
        help="Use an explicit legacy_spatial YAML profile when no saved run config is available.",
    )
    parser.add_argument("--resize", type=int, help="Override evaluation resize for compatibility checks.")
    parser.add_argument("--crop", type=int, help="Override evaluation center crop; use 0 to disable crop.")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.expected_training_epochs is not None:
        if not args.external_dataset or args.expected_training_epochs < 1:
            parser.error("--expected-training-epochs requires external evaluation and a positive budget")
    if args.external_dataset:
        if not args.model:
            parser.error("--external-dataset requires an explicit --model CVC checkpoint")
        if args.resize is not None or args.crop is not None or args.legacy_spatial != "off":
            parser.error("External evaluation uses recorded CVC preprocessing; spatial overrides are disabled")
    for value in (args.result_name, args.prediction_dir_name, args.sample_metrics_name):
        if value and (Path(value).name != value or "\\" in value or value in {".", ".."}):
            parser.error("Output names must be single file or directory names")
    if args.batch_size_test is not None and args.batch_size_test < 1:
        parser.error("--batch-size-test must be at least 1")
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if args.hd95_workers < 1:
        parser.error("--hd95-workers must be at least 1")
    if not 0 <= args.diagnostic_outlier_percent <= 100:
        parser.error("--diagnostic-outlier-percent must be in [0, 100]")

    project_root = PROJECT_ROOT
    os.chdir(project_root)
    full_cfg = load_dataset_config(args.config, project_root, args.model_name)
    cfg_train, cfg_test = full_cfg["train"], full_cfg["test"]
    model_name = cfg_train["model_name"]
    device = torch.device("cuda:0" if args.device == "cuda" and torch.cuda.is_available() else args.device)
    model_path = find_checkpoint(args.model, model_name, full_cfg["name"], args.output_root)
    if args.model and not args.model_name:
        model_name = infer_model_name(model_path) or model_name
        full_cfg = load_dataset_config(args.config, project_root, model_name)
        cfg_train, cfg_test = full_cfg["train"], full_cfg["test"]
    cfg_train["model_name"] = model_name
    saved_cfg = load_run_config(model_path)
    if args.external_dataset and args.model_name and saved_cfg and saved_cfg.get("model_name"):
        recorded_model = saved_cfg["model_name"]
        if recorded_model == LEGACY_GUIDED_MODEL_NAME:
            recorded_model = MAIN_MODEL_NAME
        if _canonical_name(args.model_name) != _canonical_name(recorded_model):
            raise ValueError(f"Requested model {args.model_name} differs from checkpoint model {recorded_model}")
    if args.external_dataset and not args.model_name and saved_cfg and saved_cfg.get("model_name"):
        model_name = saved_cfg["model_name"]
        if model_name == LEGACY_GUIDED_MODEL_NAME:
            model_name = MAIN_MODEL_NAME
    external_protocol = (source_evaluation_protocol(saved_cfg, full_cfg["name"])
                         if args.external_dataset else None)
    if args.expected_training_epochs is not None and saved_cfg.get("epochs") != args.expected_training_epochs:
        raise ValueError(f"Recorded CVC training epochs={saved_cfg.get('epochs')}, "
                         f"expected {args.expected_training_epochs}; refusing a different training budget")
    if saved_cfg:
        saved_dataset = (saved_cfg.get("_run_metadata") or {}).get("dataset_name")
        if saved_dataset and saved_dataset != full_cfg["name"]:
            raise ValueError(f"Checkpoint dataset {saved_dataset} does not match {full_cfg['name']}")
        preserved_data_keys = {
            "data_root": cfg_train.get("data_root"),
            "image_ext": cfg_train.get("image_ext"),
            "label_ext": cfg_train.get("label_ext"),
        }
        cfg_train.update(saved_cfg)
        if is_linkan_model(model_name):
            # Historical run configs predate the nested encoder. Do not leave
            # the new YAML's encoder selector behind when loading those runs.
            cfg_train["linkan_encoder_type"] = saved_cfg.get("linkan_encoder_type", "legacy")
            cfg_train["architecture"] = copy.deepcopy(saved_cfg.get("architecture") or {})
        cfg_train.update({key: value for key, value in preserved_data_keys.items() if value is not None})
        cfg_train["model_name"] = model_name

    evaluation_dataset = args.external_dataset or full_cfg["name"]
    external_provenance = None
    if args.external_dataset:
        images, labels, external_provenance = load_external_pairs(args.external_data_root, args.external_dataset)
    else:
        images, labels = collect_paired_dirs(
            cfg_test["test_image_dir"], cfg_test["test_label_dir"], cfg_train["image_ext"], cfg_train.get("label_ext"), strict=True
        )
    if not images:
        raise RuntimeError("Test set is empty")
    saved_test = (saved_cfg or {}).get("_run_metadata", {}).get("test") or {}
    cfg_test.update({key: value for key, value in saved_test.items()
                     if key not in {"test_image_dir", "test_label_dir", "num_workers"}})
    if external_protocol is not None:
        # Current YAML defaults must not replace the source run's preprocessing.
        for key in ("resize", "crop", "normalize", "metric_spacing"):
            cfg_test.pop(key, None)
        cfg_test.update({key: value for key, value in external_protocol.items()
                         if key not in {"test_image_dir", "test_label_dir", "num_workers"}})
    empty_policy = args.hd95_empty_policy or cfg_test.get("hd95_empty_policy", "exclude")
    if empty_policy not in EMPTY_POLICIES:
        raise ValueError(f"Unsupported HD95 empty policy: {empty_policy}")
    args.batch_size_test = args.batch_size_test or int(cfg_test.get("batch_size", 16))
    eval_cfg = dict(cfg_train)
    for key in ("resize", "crop", "normalize", "metric_spacing"):
        if key in cfg_test:
            eval_cfg[key] = cfg_test[key]
    if not saved_cfg:
        use_legacy_spatial = args.legacy_spatial in {"auto", "on"}
        if use_legacy_spatial:
            legacy_spatial = get_legacy_spatial_config(full_cfg["name"], model_name)
            eval_cfg.update(legacy_spatial)
            print(
                "[Legacy] run_config.json not found; using dataset-specific preprocessing: "
                f"resize={legacy_spatial['resize']}, crop={legacy_spatial['crop']}, "
                f"normalize={legacy_spatial['normalize']}"
            )
        else:
            eval_cfg["resize"] = cfg_test.get("resize", cfg_train["resize"])
    if args.resize is not None:
        eval_cfg["resize"] = int(args.resize)
    if args.crop is not None:
        eval_cfg["crop"] = int(args.crop) if int(args.crop) > 0 else None
    eval_cfg = normalize_eval_spatial_config(eval_cfg)
    metric_spacing = metric_spacing_from_cfg(eval_cfg, ndim=2) or (1.0, 1.0)
    test_signature = paired_data_signature(images, labels)
    dataset = SalObjDataset(images, labels, make_test_transform(eval_cfg))
    num_workers = (
        int(args.num_workers)
        if args.num_workers is not None
        else int(cfg_test.get("num_workers", 0))
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size_test,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=(
            bool(cfg_test.get("persistent_workers", False))
            and num_workers > 0
        ),
        **(
            {"prefetch_factor": max(1, int(cfg_test.get("prefetch_factor", 2)))}
            if num_workers > 0
            else {}
        ),
    )

    raw_state = load_state(model_path, device)
    has_dec5 = any(
        str(key).startswith(("model.dec5.", "dec5."))
        for key in raw_state
    )
    if is_linkan_model(model_name):
        if not has_dec5:
            raise RuntimeError(
                "Checkpoint is incompatible with the fixed LINKAN: "
                "the required dec5 decoder block is missing."
            )
        if any(
            "gradient_prior_generator.edge_net." in str(key)
            and ".transform." in str(key)
            for key in raw_state
        ):
            raise RuntimeError(
                "Checkpoint is incompatible with the fixed LINKAN: it uses "
                "the removed transform/component_fusion MGPG implementation. "
                "Use the original training code for this checkpoint or retrain "
                "with the current fixed architecture."
            )
        skip_type = cfg_train.get("linkan_skip_fusion_type", "pbsf")
        if bool(cfg_train.get("linkan_use_ubsf", True)) and skip_type in {"pbsf", "ubsf"}:
            missing_scales = [name for name in ("skip1", "skip2", "skip3", "skip4")
                              if not any(str(key).endswith(f"{name}.alpha_logit") for key in raw_state)]
            if missing_scales:
                raise RuntimeError(f"Checkpoint is missing gated PBSF weights for {missing_scales}.")
        print(f"[LINKAN] Configured encoder: {cfg_train.get('linkan_encoder_type', 'legacy')}")
    if not saved_cfg and str(model_name).lower().replace("-", "_") in {"swin_unet", "swinunet"}:
        inferred_swin = infer_legacy_swin_config(raw_state)
        if inferred_swin:
            cfg_train.update(inferred_swin)
            print(
                "[Legacy] inferred Swin-Unet architecture from checkpoint: "
                f"img_size={inferred_swin['swin_img_size']}, "
                f"window_size={inferred_swin['swin_window_size']}"
            )

    model = build_model(cfg_train).to(device)
    architecture_contract = model_architecture_contract(model)
    print(f"[Architecture] {json.dumps(architecture_contract)}", flush=True)
    input_contract = model_input_contract(model, eval_cfg)
    print(f"[Input] {json.dumps(input_contract)}", flush=True)
    state = align_state_dict_to_model(raw_state, model)
    model.load_state_dict(state, strict=True)
    model.eval()
    with torch.no_grad():
        params_m, flops_g, time_ms, profile_input = model_profile(model, eval_cfg, device)

    if getattr(getattr(model, "model", model), "stochastic_inference", False):
        # Profiling consumes random samples; restart the recorded inference stream.
        torch.manual_seed(int(cfg_train.get("seed", 42)))

    threshold = float(cfg_test.get("threshold", 0.5))
    run_dir = run_directory_from_checkpoint(model_path)
    reports_dir = (args.report_dir.resolve() if args.report_dir else
                   run_dir / "generalization" / evaluation_dataset if args.external_dataset else run_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    output_dir = reports_dir / args.prediction_dir_name
    saved_prediction_limit = len(dataset) if args.save_all_predictions else max(args.max_saved_predictions, 0)
    if saved_prediction_limit > 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    dice_values, iou_values, hd95_values = [], [], []
    sample_rows = []
    sample_index = 0
    checkpoint_type = infer_checkpoint_type(model_path)
    checkpoint_epoch = infer_checkpoint_epoch(saved_cfg, checkpoint_type)
    print(f"[Test] batch_size={args.batch_size_test}, HD95 CPU workers={args.hd95_workers}")
    with ThreadPoolExecutor(max_workers=args.hd95_workers, thread_name_prefix="hd95") as hd95_pool:
        with torch.no_grad():
            for batch in tqdm(loader, desc="[Test]", unit="batch"):
                images_tensor = batch["image"].float().to(device, non_blocking=device.type == "cuda")
                logits = primary_logits(model(images_tensor))
                predictions = (torch.sigmoid(logits)[:, 0].cpu().numpy() > threshold).astype(np.uint8)
                targets = (batch["label"][:, 0].numpy() > 0.5).astype(np.uint8)

                batch_dice, batch_iou = batch_overlap_metrics(predictions, targets)
                batch_hd95 = list(hd95_pool.map(sample_hd95, predictions, targets, repeat(metric_spacing), repeat(empty_policy)))
                for offset, (pred, dice, iou, distance) in enumerate(
                    zip(predictions, batch_dice, batch_iou, batch_hd95)
                ):
                    index = sample_index + offset
                    dice = float(dice)
                    iou = float(iou)
                    distance = float(distance)
                    pred_fg = int(pred.sum())
                    target_fg = int(targets[offset].sum())
                    pred_empty = pred_fg == 0
                    gt_empty = target_fg == 0
                    image_path = Path(batch["image_path"][offset])
                    label_path = Path(batch["label_path"][offset])
                    dice_values.append(dice)
                    iou_values.append(iou)
                    hd95_values.append(distance)
                    sample_rows.append(
                        {
                            "sample_index": index,
                            "dataset": evaluation_dataset,
                            "source_dataset": full_cfg["name"],
                            "method": model_name,
                            "seed": saved_cfg.get("seed", "") if isinstance(saved_cfg, dict) else "",
                            "image_name": image_path.name,
                            "image_path": str(image_path),
                            "label_path": str(label_path),
                            "dice": dice,
                            "iou": iou,
                            "hd95": distance,
                            "hd95_diagonal": (_hd95_safe(pred, targets[offset], spacing=metric_spacing,
                                                          empty_policy="diagonal")
                                              if pred_empty or gt_empty else distance),
                            "hd95_status": ("both_empty" if pred_empty and gt_empty else
                                            "one_empty" if pred_empty or gt_empty else "ok"),
                            "metric_version": METRIC_VERSION,
                            "hd95_empty_policy": empty_policy,
                            "eval_height": int(pred.shape[0]),
                            "eval_width": int(pred.shape[1]),
                            "pred_foreground_pixels": pred_fg,
                            "gt_foreground_pixels": target_fg,
                            "pred_empty": pred_empty,
                            "gt_empty": gt_empty,
                            "empty_pred_nonempty_gt": pred_empty and not gt_empty,
                            "checkpoint_type": checkpoint_type,
                            "checkpoint_epoch": checkpoint_epoch,
                            "checkpoint_path": str(model_path),
                        }
                    )
                    if index < saved_prediction_limit:
                        stem = image_path.stem
                        hd_text = "nan" if not np.isfinite(distance) else f"{distance:.4f}"
                        name = f"{index:05d}_{stem}_dice{dice:.4f}_iou{iou:.4f}_hd95{hd_text}.png"
                        cv2.imwrite(str(output_dir / name), pred * 255)
                sample_index += predictions.shape[0]

    pred_empty_count = sum(1 for row in sample_rows if row["pred_empty"])
    gt_empty_count = sum(1 for row in sample_rows if row["gt_empty"])
    empty_pred_nonempty_gt_count = sum(1 for row in sample_rows if row["empty_pred_nonempty_gt"])
    result = {
        "dice": float(np.mean(dice_values)),
        "iou": float(np.mean(iou_values)),
        **summarize_hd95(hd95_values, [row["pred_empty"] for row in sample_rows],
                        [row["gt_empty"] for row in sample_rows]),
        "hd95_diagonal": float(np.mean([row["hd95_diagonal"] for row in sample_rows])),
    }
    diagnostic = (diagnostic_outlier_summary(sample_rows, args.diagnostic_outlier_percent)
                  if args.diagnostic_outlier_percent > 0 else None)
    # No valid surface pair is undefined, never a perfect zero score.
    hd95_text = "undefined" if result["hd95"] is None else f"{result['hd95']:.4f}"
    result_path = reports_dir / args.result_name
    with open(result_path, "w", encoding="utf-8") as stream:
        stream.write(f"model: {model_path.resolve()}\n")
        stream.write(f"source_dataset: {full_cfg['name']}\n")
        stream.write(f"evaluation_dataset: {evaluation_dataset}\n")
        stream.write(f"params_m: {params_m:.4f}\n")
        stream.write(f"model_architecture: {json.dumps(architecture_contract)}\n")
        if is_linkan_model(model_name):
            stream.write(f"pbsf_config: {json.dumps((cfg_train.get('architecture') or {}).get('pbsf') or {})}\n")
        stream.write(f"flops_g: {flops_g:.4f}\n")
        stream.write(f"time_ms: {time_ms:.4f}\n")
        stream.write(f"profile_input: {profile_input}\n")
        stream.write(f"batch_size_test: {args.batch_size_test}\n")
        stream.write(f"hd95_workers: {args.hd95_workers}\n")
        stream.write(f"test_resize: {eval_cfg.get('resize')}\n")
        stream.write(f"input_contract: {json.dumps(input_contract)}\n")
        stream.write(f"test_crop: {eval_cfg.get('crop')}\n")
        stream.write(f"normalize: {eval_cfg.get('normalize', False)}\n")
        stream.write(f"metric_spacing: {metric_spacing}\n")
        stream.write(f"metric_version: {METRIC_VERSION}\n")
        stream.write(f"hd95_empty_policy: {empty_policy}\n")
        stream.write("metric_unit: evaluation_grid_units; pixels when spacing=(1,1)\n")
        stream.write(f"hd95_valid_n: {result['hd95_valid_n']}\n")
        stream.write(f"hd95_diagonal: {result['hd95_diagonal']:.6f}\n")
        stream.write(f"test_samples: {len(dice_values)}\n")
        stream.write(f"pred_empty_count: {pred_empty_count}\n")
        stream.write(f"gt_empty_count: {gt_empty_count}\n")
        stream.write(f"empty_pred_nonempty_gt_count: {empty_pred_nonempty_gt_count}\n")
        stream.write(f"dice: {result['dice']:.4f}\n")
        stream.write(f"iou: {result['iou']:.4f}\n")
        stream.write(f"hd95: {hd95_text}\n")
        if diagnostic is not None:
            stream.write("diagnostic_purpose: posthoc_diagnostic_only\n")
            for key in ("method", "outlier_percent", "median_dice", "lower_bound", "upper_bound", "status",
                        "total_samples", "retained_samples", "excluded_count"):
                stream.write(f"diagnostic_{key}: {diagnostic[key]}\n")
            for key in ("dice", "iou", "hd95"):
                value = (diagnostic["metrics"] or {}).get(key)
                stream.write(f"diagnostic_{key}: {value if value is not None else 'undefined'}\n")
    metadata = (saved_cfg or {}).get("_run_metadata") or {}
    evaluation = {
        "metric_version": METRIC_VERSION,
        "dataset": evaluation_dataset, "method": model_name,
        "seed": (saved_cfg or {}).get("seed"), "checkpoint_type": checkpoint_type,
        "checkpoint_epoch": checkpoint_epoch,
        "checkpoint_path": str(model_path.resolve()), "checkpoint_sha256": file_sha256(model_path),
        "training_source": metadata.get("model_version"),
        "training_data_signatures": metadata.get("data_signatures"),
        "test_signature": test_signature, "test_samples": len(sample_rows),
        "evaluation_protocol": {
            "hd95_definition": "percentile95(concat(surface_pred_to_gt, surface_gt_to_pred))",
            "connectivity": 1, "spacing": metric_spacing,
            "hd95_empty_policy": empty_policy, "grid": "transformed_input",
            "resize": eval_cfg["resize"], "crop": eval_cfg.get("crop"),
            "normalize": eval_cfg.get("normalize"), "threshold": threshold,
        },
        "training_protocol": {key: (saved_cfg or {}).get(key) for key in
                              ("epochs", "batch_size", "validation", "optimizer", "scheduler",
                               "loss", "augmentation", "deterministic", "drop_last")},
        "model_architecture": architecture_contract,
        "metrics": result,
    }
    if args.external_dataset:
        evaluation.update({"evaluation_type": "external_generalization", "source_dataset": full_cfg["name"],
                           "target_dataset": evaluation_dataset, "external_data": external_provenance})
    if diagnostic is not None:
        evaluation["diagnostic_subset"] = diagnostic
    write_json(result_path.with_suffix(".json"), evaluation)
    if args.sample_metrics_name:
        sample_metrics_path = reports_dir / args.sample_metrics_name
        with open(sample_metrics_path, "w", encoding="utf-8", newline="") as stream:
            fieldnames = [
                "sample_index",
                "dataset",
                "source_dataset",
                "method",
                "seed",
                "image_name",
                "image_path",
                "label_path",
                "dice",
                "iou",
                "hd95",
                "hd95_diagonal", "hd95_status", "metric_version", "hd95_empty_policy",
                "eval_height", "eval_width",
                "pred_foreground_pixels",
                "gt_foreground_pixels",
                "pred_empty",
                "gt_empty",
                "empty_pred_nonempty_gt",
                "checkpoint_type",
                "checkpoint_epoch",
                "checkpoint_path",
            ]
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sample_rows)
    print(f"Dice: {result['dice']:.4f}")
    print(f"IoU: {result['iou']:.4f}")
    print(f"HD95: {hd95_text}; valid={result['hd95_valid_n']}/{len(sample_rows)}; "
          f"diagonal-penalized={result['hd95_diagonal']:.4f}")
    print(
        "Empty masks: "
        f"pred={pred_empty_count}, gt={gt_empty_count}, "
        f"pred_empty_gt_nonempty={empty_pred_nonempty_gt_count}"
    )
    print(f"Saved: {result_path}")
    if diagnostic is not None:
        print(f"Automatic diagnostic range: median={diagnostic['median_dice']}, "
              f"deviation={diagnostic['outlier_percent']}%, "
              f"bounds=[{diagnostic['lower_bound']}, {diagnostic['upper_bound']}], status={diagnostic['status']}; "
              f"retained={diagnostic['retained_samples']}/{diagnostic['total_samples']}, "
              f"excluded={diagnostic['excluded_count']}; details and excluded names in {result_path.with_suffix('.json')}")
        if diagnostic["metrics"]:
            subset = diagnostic["metrics"]
            print(f"Diagnostic subset: Dice={subset['dice']:.4f}, IoU={subset['iou']:.4f}, HD95={subset['hd95']}")
        else:
            print("Diagnostic subset: undefined (no samples retained)")
    if args.sample_metrics_name:
        print(f"Sample metrics: {sample_metrics_path}")


if __name__ == "__main__":
    main()
