import argparse
import csv
import hashlib
import inspect
import json
import os
import random
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs import load_dataset_config
from src import PROJECT_ROOT
from src.data.dataset import SalObjDataset, collect_paired_dirs
from src.utils.experiment import DEFAULT_OUTPUT_ROOT, paired_data_signature
from src.utils.metrics import _hd95_safe
from src.models.losses import build_loss
from src.models import build_model
from src.models.common import model_architecture_contract, model_input_contract
from src.models.factory import is_linkan_model


FRAMEWORK_VERSION = "linkan-v11-kik-guided-mgpg-gated-pbsf"
MODEL_SOURCE_FILES = (
    "main.py",
    "configs/__init__.py",
    "src/__init__.py",
    "src/data/dataset.py",
    "src/data/generalization.py",
    "src/trainer.py",
    "src/evaluation.py",
    "src/utils/metrics.py",
    "src/utils/experiment.py",
    "scripts/run_glas_ablation.py",
    "scripts/ablation_variants.py", "scripts/run_ablation.py",
)


def set_seed(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def _normalization_transform(cfg):
    normalize = cfg.get("normalize", False)
    if not normalize or (isinstance(normalize, dict) and not normalize.get("enabled", True)):
        return None
    if isinstance(normalize, dict):
        mean = normalize.get("mean", [0.485, 0.456, 0.406])
        std = normalize.get("std", [0.229, 0.224, 0.225])
    else:
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    return A.Normalize(mean=mean, std=std, max_pixel_value=255.0)


def _gaussian_noise(augmentation):
    probability = float(augmentation.get("gaussian_noise_p", 0.0))
    if probability <= 0:
        return None
    std_range = tuple(float(value) for value in augmentation.get("gaussian_noise_std_range", [0.01, 0.05]))
    if "std_range" in inspect.signature(A.GaussNoise).parameters:
        return A.GaussNoise(std_range=std_range, p=probability)
    var_limit = tuple((255.0 * value) ** 2 for value in std_range)
    return A.GaussNoise(var_limit=var_limit, p=probability)


def make_transform(cfg, train=False):
    resize = cfg["resize"]
    height, width = resize if isinstance(resize, (list, tuple)) else (resize, resize)
    steps = [A.Resize(int(height), int(width), interpolation=cv2.INTER_LINEAR)]
    crop = cfg.get("crop")
    if crop:
        crop_height, crop_width = crop if isinstance(crop, (list, tuple)) else (crop, crop)
        crop_cls = A.RandomCrop if train else A.CenterCrop
        steps.append(crop_cls(int(crop_height), int(crop_width)))

    augmentation = cfg.get("augmentation") or {}
    if train and augmentation.get("enabled", False):
        steps.extend(
            [
                A.HorizontalFlip(p=float(augmentation.get("hflip_p", 0.0))),
                A.VerticalFlip(p=float(augmentation.get("vflip_p", 0.0))),
                A.RandomRotate90(p=float(augmentation.get("rotate90_p", 0.0))),
            ]
        )
        affine_p = float(augmentation.get("affine_p", 0.0))
        if affine_p > 0:
            degrees = float(augmentation.get("rotation_degrees", 0.0))
            scale = tuple(float(value) for value in augmentation.get("scale_range", [1.0, 1.0]))
            steps.append(A.Affine(scale=scale, rotate=(-degrees, degrees), p=affine_p))
        noise = _gaussian_noise(augmentation)
        if noise is not None:
            steps.append(noise)
        blur_p = float(augmentation.get("gaussian_blur_p", 0.0))
        if blur_p > 0:
            sigma = tuple(float(value) for value in augmentation.get("gaussian_blur_sigma_range", [0.5, 1.0]))
            steps.append(A.GaussianBlur(sigma_limit=sigma, p=blur_p))
        bc_p = float(augmentation.get("brightness_contrast_p", 0.0))
        if bc_p > 0:
            steps.append(
                A.RandomBrightnessContrast(
                    brightness_limit=float(augmentation.get("brightness_limit", 0.0)),
                    contrast_limit=float(augmentation.get("contrast_limit", 0.0)),
                    p=bc_p,
                )
            )
        gamma_p = float(augmentation.get("gamma_p", 0.0))
        if gamma_p > 0:
            steps.append(A.RandomGamma(gamma_limit=tuple(augmentation.get("gamma_limit", [100, 100])), p=gamma_p))

    normalize = _normalization_transform(cfg)
    if normalize is not None:
        steps.append(normalize)
    transform = A.Compose(steps)
    if hasattr(transform, "set_random_seed"):
        transform.set_random_seed(int(cfg.get("seed", 42)))
    return transform


def split_train_val(images, labels, val_ratio, seed):
    pairs = list(zip(images, labels))
    random.Random(int(seed)).shuffle(pairs)
    val_count = max(1, int(round(len(pairs) * float(val_ratio))))
    if val_count >= len(pairs):
        raise ValueError("Validation split leaves no training samples.")
    train_pairs, val_pairs = pairs[:-val_count], pairs[-val_count:]
    train_images, train_labels = map(list, zip(*train_pairs))
    val_images, val_labels = map(list, zip(*val_pairs))
    return train_images, train_labels, val_images, val_labels


def seed_loader_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    info = torch.utils.data.get_worker_info()
    transform = info.dataset.transform
    if hasattr(transform, "set_random_seed"):
        transform.set_random_seed(seed)


def make_loader(images, labels, cfg, train=False):
    dataset = SalObjDataset(images, labels, make_transform(cfg, train=train))
    workers = int(cfg.get("num_workers", 0))
    loader_kwargs = dict(
        dataset=dataset,
        batch_size=int(cfg["batch_size"]),
        shuffle=bool(cfg.get("shuffle", True)) if train else False,
        num_workers=workers,
        drop_last=bool(cfg.get("drop_last", True)) if train else False,
        pin_memory=bool(cfg.get("pin_memory", True)) and torch.cuda.is_available(),
        persistent_workers=bool(cfg.get("persistent_workers", False)) and workers > 0,
        worker_init_fn=seed_loader_worker,
        generator=torch.Generator().manual_seed(int(cfg["seed"])),
    )
    if workers > 0:
        loader_kwargs["prefetch_factor"] = max(1, int(cfg.get("prefetch_factor", 2)))
    return DataLoader(**loader_kwargs)


def primary_logits(output):
    if isinstance(output, dict) and torch.is_tensor(output.get("main")):
        return output["main"]
    if torch.is_tensor(output):
        return output
    raise TypeError("Model output does not follow the unified contract.")


def batch_metrics(logits, labels, threshold=0.5, compute_hd95=True, spacing=None, empty_policy="exclude"):
    pred = (torch.sigmoid(logits) > threshold).float()
    target = (labels > 0.5).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    pred_sum = pred.sum(dim=(1, 2, 3))
    target_sum = target.sum(dim=(1, 2, 3))
    union = pred_sum + target_sum - intersection
    eps = 1e-6
    dice = (2.0 * intersection + eps) / (pred_sum + target_sum + eps)
    iou = (intersection + eps) / (union + eps)
    distances = []
    if compute_hd95:
        for pred_mask, target_mask in zip(
            pred[:, 0].detach().cpu().numpy().astype(bool),
            target[:, 0].detach().cpu().numpy().astype(bool),
        ):
            distances.append(_hd95_safe(pred_mask, target_mask, spacing=spacing, empty_policy=empty_policy))
    return dice.tolist(), iou.tolist(), distances


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5, compute_hd95=False):
    model.eval()
    dice_values, iou_values, hd95_values = [], [], []
    for batch in loader:
        images = batch["image"].float().to(device, non_blocking=device.type == "cuda")
        labels = batch["label"].float().to(device, non_blocking=device.type == "cuda")
        logits = primary_logits(model(images))
        dice, iou, hd95 = batch_metrics(
            logits,
            labels,
            threshold,
            compute_hd95=compute_hd95,
        )
        dice_values.extend(dice)
        iou_values.extend(iou)
        hd95_values.extend(hd95)
    return {
        "dice": float(np.mean(dice_values)),
        "iou": float(np.mean(iou_values)),
        "hd95": (float(np.nanmean(hd95_values))
                 if hd95_values and not np.isnan(hd95_values).all() else float("nan")),
    }


def build_optimizer(model, cfg):
    optimizer_cfg = cfg["optimizer"]
    if str(optimizer_cfg.get("type", "")).lower() != "adamw":
        raise ValueError("The unified framework only supports AdamW.")
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(optimizer_cfg["learning_rate"]),
        weight_decay=float(optimizer_cfg["weight_decay"]),
        betas=tuple(optimizer_cfg.get("betas", [0.9, 0.999])),
        eps=float(optimizer_cfg.get("eps", 1e-8)),
    )


def build_scheduler(optimizer, cfg):
    scheduler_cfg = cfg["scheduler"]
    scheduler_type = str(scheduler_cfg.get("type", "none")).lower()
    if scheduler_type == "none":
        return None
    if scheduler_type == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(cfg["epochs"]),
            eta_min=float(scheduler_cfg.get("min_learning_rate", 0.0)),
        )
    if scheduler_type == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(scheduler_cfg.get("factor", 0.5)),
            patience=int(scheduler_cfg.get("patience", 8)),
            min_lr=float(scheduler_cfg.get("min_learning_rate", 0.0)),
        )
    raise ValueError(f"Unsupported common scheduler: {scheduler_type}")


def model_version(project_root):
    hashes = {}
    model_files = sorted(path.relative_to(project_root).as_posix()
                         for path in (Path(project_root) / "src" / "models").rglob("*.py"))
    for relative in dict.fromkeys((*MODEL_SOURCE_FILES, *model_files)):
        path = Path(project_root) / relative
        hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    combined = hashlib.sha256("".join(hashes.values()).encode("ascii")).hexdigest()
    return {"framework": FRAMEWORK_VERSION, "source_sha256": combined, "files": hashes}


def create_run_directory(base, run_name):
    if not run_name or Path(run_name).name != run_name or "\\" in run_name or run_name in {".", ".."}:
        raise ValueError("Run name must be a single directory name.")
    path = Path(base) / run_name
    path.mkdir(parents=True, exist_ok=False)
    return path


def save_checkpoint(path, model, optimizer, scheduler, epoch, metrics, effective_config, version):
    if path.exists():
        path.unlink()
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_architecture": model_architecture_contract(model),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "epoch": int(epoch),
            "metrics": metrics,
            "effective_config": effective_config,
            "model_version": version,
        },
        path,
    )


def checkpoint_architecture_matches(saved, current):
    if saved == current:
        return True
    if not isinstance(saved, dict) or saved.get("model_class") != "LINKAN":
        return False
    # These fields were added to the report after older LINKAN runs. Keep
    # checking their values when present and strictly load the checkpoint below.
    added_metadata = {"gradient_prior_type", "gradient_prior_class"}
    return saved == {
        key: value for key, value in current.items()
        if key in saved or key not in added_metadata
    }


def save_training_curves(log_path, output_path):
    """Render the latest CSV history to a PNG that can be watched during training."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[Warning] Failed to import matplotlib; training curve not saved: {exc}")
        return False

    rows = []
    with open(log_path, "r", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            rows.append(row)
    if not rows:
        return False

    def series(name):
        values = []
        for row in rows:
            try:
                values.append(float(row[name]))
            except (KeyError, TypeError, ValueError):
                values.append(float("nan"))
        return values

    epochs = series("epoch")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=150)
    plots = [
        ("loss", "Train Loss", "Loss"),
        ("val_dice", "Validation Dice", "Dice"),
        ("val_iou", "Validation IoU", "IoU"),
    ]
    for axis, (name, title, ylabel) in zip(axes, plots):
        axis.plot(
            epochs,
            series(name),
            marker="o",
            markersize=3.5,
            linewidth=1.6,
        )
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f".{output_path.stem}.updating{output_path.suffix}"
    )
    try:
        fig.savefig(temporary_path, format=output_path.suffix.lstrip(".") or "png")
        os.replace(temporary_path, output_path)
    finally:
        plt.close(fig)
    return True


def train(cfg, model_dir, device, effective_config=None, max_train_batches=None, resume=False,
          resume_source_policy="strict"):
    if resume_source_policy not in {"strict", "checkpoint"}:
        raise ValueError("resume_source_policy must be strict or checkpoint")
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError("Run directory must be created with create_run_directory before training.")
    old_run = None
    if resume and (model_dir / "run_config.json").is_file():
        old_run = json.loads((model_dir / "run_config.json").read_text(encoding="utf-8"))
        if not isinstance(old_run, dict):
            raise ValueError(f"Invalid saved run config: {model_dir / 'run_config.json'}")
        if int(old_run["epochs"]) != int(cfg["epochs"]):
            raise ValueError(f"Cannot change total training epochs from {old_run['epochs']} to {cfg['epochs']} "
                             "when resuming; start a new run name")
    image_dir = os.path.join(cfg["data_root"], cfg.get("img_subdir", "images"))
    label_dir = os.path.join(cfg["data_root"], cfg.get("label_subdir", "labels"))
    images, labels = collect_paired_dirs(image_dir, label_dir, cfg["image_ext"], cfg.get("label_ext"), strict=True)
    if not images:
        raise RuntimeError(f"No training samples found under {cfg['data_root']}")

    validation_cfg = cfg["validation"]
    split = split_train_val(images, labels, validation_cfg["ratio"], validation_cfg["seed"])
    data_signatures = {
        "train": paired_data_signature(split[0], split[1]),
        "validation": paired_data_signature(split[2], split[3]),
    }
    train_loader = make_loader(split[0], split[1], cfg, train=True)
    val_loader = make_loader(split[2], split[3], cfg, train=False)
    if not len(train_loader):
        raise ValueError("Training loader is empty; reduce batch_size or set data.drop_last: false in YAML.")

    model = build_model(cfg).to(device)
    architecture_contract = model_architecture_contract(model)
    print(f"[Architecture] {json.dumps(architecture_contract)}", flush=True)
    print(f"[Parameters] {sum(p.numel() for p in model.parameters()):,}", flush=True)
    input_contract = model_input_contract(model, cfg)
    print(f"[Input] {json.dumps(input_contract)}", flush=True)
    criterion = build_loss(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    effective_config = effective_config or {"train": cfg}
    effective_config["data_signatures"] = data_signatures
    version = model_version(PROJECT_ROOT)
    source_migration = None
    if old_run is not None:
        old_metadata = old_run.get("_run_metadata") or {}
        if old_metadata.get("data_signatures") and old_metadata["data_signatures"] != data_signatures:
            raise ValueError("Resume data content/split differs from the original run")
        old_source = (old_metadata.get("model_version") or {}).get("source_sha256")
        if old_source and old_source != version["source_sha256"]:
            if resume_source_policy != "checkpoint":
                raise ValueError("Resume source differs from the original run; use its archived source or "
                                 "explicitly select --resume-source-policy checkpoint for a recorded migration")
            if not old_metadata.get("data_signatures"):
                raise ValueError("Checkpoint migration requires the original training/validation data signatures")
            if not checkpoint_architecture_matches(old_metadata.get("model_architecture"), architecture_contract):
                raise ValueError("Checkpoint migration architecture differs from the saved run")
            if old_metadata.get("input_contract") != input_contract:
                raise ValueError("Checkpoint migration input contract differs from the saved run")
            previous = old_metadata["model_version"]
            old_files, new_files = previous.get("files") or {}, version.get("files") or {}
            source_migration = {
                "policy": "checkpoint", "time": datetime.now().isoformat(),
                "previous_source": {key: previous[key] for key in ("framework", "source_sha256", "files")
                                    if key in previous},
                "current_source_sha256": version["source_sha256"],
                "changed_files": sorted(name for name in old_files.keys() & new_files.keys()
                                        if old_files[name] != new_files[name]),
                "removed_files": sorted(set(old_files) - set(new_files)),
                "added_files": sorted(set(new_files) - set(old_files)),
            }
        history = (old_metadata.get("model_version") or {}).get("resume_source_history")
        if history:
            version["resume_source_history"] = list(history)

    checkpoint_dir = reports_dir = curves_dir = model_dir

    run_config = dict(cfg)
    run_config["_run_metadata"] = {
        "ablation": (effective_config.get("source") or {}).get("ablation"),
        "dataset_name": effective_config.get("dataset_name"),
        "test": effective_config.get("test"),
        "config_source": effective_config.get("source"),
        "model_version": version,
        "data_signatures": data_signatures,
        "split_manifest": {
            "train_images": split[0],
            "train_labels": split[1],
            "validation_images": split[2],
            "validation_labels": split[3],
        },
        "input_contract": input_contract,
        "model_architecture": architecture_contract,
    }
    run_config_path = reports_dir / "run_config.json"

    loss_names = ("main", "aux_d2", "aux_d3", "edge", "coarse")
    if getattr(getattr(model, "model", model), "uses_model_aux_loss", False):
        loss_names += ("model_aux",)
    fields = ["epoch", "loss"]
    fields.extend(f"loss_{name}" for name in loss_names)
    fields.extend(f"active_weight_{name}" for name in loss_names)
    fields.extend(["active_weight_sum", "loss_scale"])
    fields.extend(["val_dice", "val_iou", "val_hd95", "lr", "best_checkpoint"])
    log_path = reports_dir / "training_log.csv"
    if not log_path.exists():
        with open(log_path, "x", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=fields).writeheader()

    model_name = cfg["model_name"]
    best_path = checkpoint_dir / f"{model_name}_best.pth"
    last_path = checkpoint_dir / f"{model_name}_last.pth"
    resume_path = checkpoint_dir / f"{model_name}_resume.pth"
    best_dice = -1.0
    best_epoch = 0
    last_metrics = None
    start_epoch = 1
    threshold = float(validation_cfg.get("threshold", 0.5))
    curve_update_interval = max(1, int(cfg.get("curve_update_interval", 1)))
    curve_path = curves_dir / "training_curves.png"

    if resume:
        checkpoint = None
        checkpoint_path = None
        saved_best_checkpoint = None
        for candidate in (resume_path, last_path, best_path):
            if not candidate.is_file():
                continue
            loaded = torch.load(candidate, map_location=device, weights_only=False)
            if not isinstance(loaded, dict) or "model_state_dict" not in loaded:
                continue
            if candidate == best_path:
                saved_best_checkpoint = loaded
            if checkpoint is None or int(loaded.get("epoch", 0)) > int(checkpoint.get("epoch", 0)):
                checkpoint = loaded
                checkpoint_path = candidate
        if checkpoint is not None:
            if source_migration is not None:
                if not checkpoint_architecture_matches(checkpoint.get("model_architecture"), architecture_contract):
                    raise ValueError("Checkpoint migration architecture does not match the selected checkpoint")
                if checkpoint.get("optimizer_state_dict") is None:
                    raise ValueError("Checkpoint migration requires the saved optimizer state")
                if scheduler is not None and checkpoint.get("scheduler_state_dict") is None:
                    raise ValueError("Checkpoint migration requires the saved scheduler state")
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            if checkpoint.get("optimizer_state_dict") is not None:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            checkpoint_epoch = int(checkpoint.get("epoch", 0))
            start_epoch = checkpoint_epoch + 1
            last_metrics = checkpoint.get("metrics")

            retained_rows = []
            discarded_rows = []
            with open(log_path, "r", newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                for row in reader:
                    try:
                        row_epoch = int(row.get("epoch", 0))
                    except (TypeError, ValueError):
                        discarded_rows.append(row)
                        continue
                    if row_epoch <= checkpoint_epoch:
                        retained_rows.append(row)
                        try:
                            row_dice = float(row.get("val_dice", "nan"))
                        except (TypeError, ValueError):
                            row_dice = float("nan")
                        if np.isfinite(row_dice) and row_dice > best_dice:
                            best_dice = row_dice
                            best_epoch = row_epoch
                    else:
                        discarded_rows.append(row)
            if discarded_rows:
                backup_path = reports_dir / f"training_log.before_resume_epoch_{checkpoint_epoch}.csv"
                if not backup_path.exists():
                    shutil.copy2(log_path, backup_path)
                with open(log_path, "w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(retained_rows)
            if saved_best_checkpoint is not None:
                saved_best_epoch = int(saved_best_checkpoint.get("epoch", 0))
                saved_best_dice = float(
                    (saved_best_checkpoint.get("metrics") or {}).get("dice", -1.0)
                )
                if saved_best_epoch <= checkpoint_epoch and saved_best_dice > best_dice:
                    best_dice = saved_best_dice
                    best_epoch = saved_best_epoch
            print(f"[Resume] Loaded {checkpoint_path} at epoch {checkpoint_epoch}; continuing at {start_epoch}.")
        else:
            with open(log_path, "r", newline="", encoding="utf-8") as stream:
                existing_rows = list(csv.DictReader(stream))
            checkpoint_files = list(model_dir.glob("*.pth")) + list(model_dir.glob("*.pt"))
            if (existing_rows or checkpoint_files or (model_dir / "summary.json").exists()
                    or any(model_dir.glob("test_results*"))):
                raise ValueError(
                    "No usable resume checkpoint found, but this run contains training records "
                    f"or checkpoint files: {model_dir}. Inspect the existing files before restarting."
                )
            checkpoint_epoch = 0
            if source_migration is not None:
                source_migration["restart_without_checkpoint"] = True
            print("[Resume] Run has no completed epochs or checkpoint files; starting epoch 1.")

    if source_migration is not None:
        if start_epoch > int(cfg["epochs"]):
            if not best_path.is_file() or not last_path.is_file():
                raise ValueError("Training is complete but final checkpoints are missing; restore the original files")
            print("[Resume] Target epochs already complete; original source metadata retained.")
            return str(best_path), str(last_path)
        source_migration.update(checkpoint_path=str(checkpoint_path) if checkpoint_path else None,
                                checkpoint_epoch=checkpoint_epoch)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        shutil.copy2(run_config_path, model_dir / f"run_config.before_source_migration_{stamp}.json")
        version.setdefault("resume_source_history", []).append(source_migration)
        with open(model_dir / f"source_migration_{stamp}.json", "x", encoding="utf-8") as stream:
            json.dump(source_migration, stream, indent=2, ensure_ascii=False)
        state_message = (
            "Starting epoch 1 from initialization."
            if checkpoint_path is None
            else "Checkpoint weights, optimizer and scheduler states restored."
        )
        print(f"[Resume source migration] Checkpoint epoch {checkpoint_epoch}; "
              f"{source_migration['previous_source']['source_sha256']} -> {version['source_sha256']}. "
              f"Model/data contracts checked. {state_message} Original configuration recorded.", flush=True)

    if start_epoch > 1:
        save_training_curves(log_path, curve_path)

    # Validate resume weights before replacing the run's architecture metadata.
    with open(run_config_path, "w", encoding="utf-8") as stream:
        json.dump(run_config, stream, indent=2, ensure_ascii=False)

    for epoch in range(start_epoch, int(cfg["epochs"]) + 1):
        model.train()
        tracked_components = (
            "total", "main", "aux_d2", "aux_d3", "edge", "coarse",
            "active_weight_main", "active_weight_aux_d2", "active_weight_aux_d3",
            "active_weight_edge", "active_weight_coarse", "active_weight_sum", "loss_scale",
        )
        if "model_aux" in loss_names:
            tracked_components += ("model_aux", "active_weight_model_aux")
        component_values = {name: [] for name in tracked_components}
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg['epochs']}", unit="batch")
        for batch_index, batch in enumerate(progress):
            inputs = batch["image"].float().to(device, non_blocking=device.type == "cuda")
            targets = batch["label"].float().to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            total, components = criterion(model(inputs), targets)
            total.backward()
            optimizer.step()
            for name in component_values:
                component_values[name].append(float(components[name].detach()))
            progress.set_postfix(loss=f"{float(total.detach()):.4f}")
            if max_train_batches is not None and batch_index + 1 >= int(max_train_batches):
                break

        # HD95 is deferred to post-training testing because its CPU
        # surface-distance computation is too expensive for every epoch.
        metrics = evaluate(
            model,
            val_loader,
            device,
            threshold,
            compute_hd95=False,
        )
        last_metrics = dict(metrics)
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(metrics["dice"])
            else:
                scheduler.step()

        if epoch == int(cfg["epochs"]):
            save_checkpoint(last_path, model, optimizer, scheduler, epoch, metrics, effective_config, version)
        elif epoch % max(1, int(cfg.get("resume_checkpoint_interval", 10))) == 0:
            save_checkpoint(resume_path, model, optimizer, scheduler, epoch, metrics, effective_config, version)
        best_checkpoint = ""
        if metrics["dice"] > best_dice:
            best_dice = metrics["dice"]
            best_epoch = epoch
            save_checkpoint(best_path, model, optimizer, scheduler, epoch, metrics, effective_config, version)
            best_checkpoint = str(best_path)
        row = {
            "epoch": epoch,
            "loss": np.mean(component_values["total"]),
            "val_dice": metrics["dice"],
            "val_iou": metrics["iou"],
            "val_hd95": metrics["hd95"],
            "lr": optimizer.param_groups[0]["lr"],
            "best_checkpoint": best_checkpoint,
        }
        row.update({f"loss_{name}": np.mean(component_values[name]) for name in loss_names})
        row.update({
            f"active_weight_{name}": np.mean(component_values[f"active_weight_{name}"])
            for name in loss_names
        })
        row["active_weight_sum"] = np.mean(component_values["active_weight_sum"])
        row["loss_scale"] = np.mean(component_values["loss_scale"])
        with open(log_path, "a", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=fields).writerow(row)
        if epoch % curve_update_interval == 0 or epoch == int(cfg["epochs"]):
            save_training_curves(log_path, curve_path)
        print(
            f"Epoch {epoch}: loss={row['loss']:.4f}, dice={metrics['dice']:.4f}, "
            f"iou={metrics['iou']:.4f}, curves={curve_path}"
        )
    summary_path = reports_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as stream:
        json.dump(
            {
                "model_name": model_name,
                "best_epoch": best_epoch,
                "best_dice": best_dice,
                "last_epoch": int(cfg["epochs"]),
                "last_metrics": last_metrics,
                "num_workers": int(cfg.get("num_workers", 0)),
                "best_checkpoint": str(best_path),
                "last_checkpoint": str(last_path),
            },
            stream,
            indent=2,
            ensure_ascii=False,
        )
    return str(best_path), str(last_path)


def run_post_training_test(args, model_name, checkpoint, result_name, prediction_dir_name):
    command = [
        sys.executable, str(PROJECT_ROOT / "main.py"), "--mode", "test", "--config", args.config, "--model-name", model_name,
        "--model", checkpoint, "--device", args.device,
        "--max-saved-predictions", str(args.max_saved_predictions),
        "--result-name", result_name,
        "--prediction-dir-name", prediction_dir_name,
        "--sample-metrics-name", result_name.replace("test_results", "sample_metrics").replace(".txt", ".csv"),
    ]
    if args.num_workers is not None:
        command.extend(["--num-workers", str(args.num_workers)])
    subprocess.run(command, check=True)


def build_parser():
    parser = argparse.ArgumentParser(description="Unified LINKAN segmentation training")
    parser.add_argument(
        "--config",
        default="brisc",
        help="Dataset preset or YAML path, for example: --config configs/cvc.yaml",
    )
    parser.add_argument("--model-name")
    parser.add_argument("--ablation", help="CVC/GlaS LINKAN variant from scripts/ablation_variants.py.")
    parser.add_argument("--seed", type=int, help="Training seed; validation split seed stays fixed.")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-name")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT,
                        help="Root for checkpoints, logs and reports; default: outputs.")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume an existing run directory and skip completed tests.")
    parser.add_argument("--resume-source-policy", choices=("strict", "checkpoint"), default="strict",
                        help="checkpoint: permit and record a source-version migration after model/data/state checks.")
    parser.add_argument("--max-saved-predictions", type=int, default=20)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    project_root = PROJECT_ROOT
    os.chdir(project_root)
    full_cfg = load_dataset_config(args.config, str(project_root), args.model_name)
    if args.ablation:
        from scripts.ablation_variants import apply_ablation
        try:
            full_cfg = apply_ablation(full_cfg, args.ablation)
        except ValueError as exc:
            parser.error(str(exc))
    cfg = full_cfg["train"]
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        cfg["batch_size"] = args.batch_size
    if args.num_workers is not None:
        if args.num_workers < 0:
            parser.error("--num-workers must be non-negative")
        cfg["num_workers"] = args.num_workers
        full_cfg["test"]["num_workers"] = args.num_workers
    now = datetime.now()
    if args.resume and not args.run_name:
        parser.error("--resume requires --run-name naming an existing run")
    run_name = args.run_name or f"{now:%Y%m%d-%H%M%S-%f}_{Path(full_cfg['effective']['config']).stem}_seed{cfg['seed']}"
    base = args.output_root.expanduser().resolve() / cfg["model_name"] / full_cfg["name"]
    target_model_dir = base / run_name
    if Path(run_name).name != run_name or "\\" in run_name or run_name in {".", ".."}:
        parser.error("--run-name must be a single directory name")
    if args.resume and not target_model_dir.is_dir():
        parser.error(f"Cannot resume missing run: {target_model_dir}")
    resuming_existing_run = args.resume and target_model_dir.is_dir()
    if resuming_existing_run:
        model_dir = target_model_dir
        saved_config_path = model_dir / "run_config.json"
        if saved_config_path.is_file():
            with open(saved_config_path, "r", encoding="utf-8") as stream:
                saved_cfg = json.load(stream)
            if not isinstance(saved_cfg, dict):
                raise ValueError(f"Invalid saved run config: {saved_config_path}")
            if saved_cfg["model_name"] != cfg["model_name"]:
                raise ValueError("Saved run model does not match the selected model")
            if args.seed is not None and args.seed != int(saved_cfg["seed"]):
                parser.error("Cannot change the training seed when resuming")
            if args.epochs is not None and args.epochs != int(saved_cfg["epochs"]):
                parser.error(f"Cannot change total training epochs from {saved_cfg['epochs']} to {args.epochs} "
                             "when resuming; use a new --run-name")
            saved_cfg["data_root"] = cfg["data_root"]
            if is_linkan_model(saved_cfg["model_name"]):
                saved_cfg.setdefault("linkan_encoder_type", "legacy")
            cfg = saved_cfg
            if args.batch_size is not None:
                cfg["batch_size"] = args.batch_size
            if args.epochs is not None:
                cfg["epochs"] = args.epochs
            if args.num_workers is not None:
                cfg["num_workers"] = args.num_workers
            full_cfg["train"] = cfg
    else:
        model_dir = create_run_directory(base, run_name)
    set_seed(int(cfg["seed"]), bool(cfg.get("deterministic", True)))
    device = torch.device("cuda:0" if args.device == "cuda" and torch.cuda.is_available() else args.device)
    effective = {
        "dataset_name": full_cfg["name"],
        "train": cfg,
        "test": full_cfg["test"],
        "source": full_cfg["effective"],
    }
    best_path, last_path = train(
        cfg,
        model_dir,
        device,
        effective,
        resume=resuming_existing_run,
        resume_source_policy=args.resume_source_policy,
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"Best checkpoint: {best_path}")
    print(f"Last checkpoint: {last_path}")
    if not args.skip_test:
        test_specs = (
            (best_path, "test_results_best.txt", "validation_best"),
            (last_path, "test_results_last.txt", "validation_last"),
        )
        for checkpoint, result_name, prediction_dir_name in test_specs:
            result_path = model_dir / result_name
            if (resuming_existing_run and result_path.is_file()
                    and result_path.stat().st_mtime_ns >= Path(checkpoint).stat().st_mtime_ns):
                from src.utils.metrics import METRIC_VERSION
                report_json = result_path.with_suffix(".json")
                report = json.loads(report_json.read_text(encoding="utf-8")) if report_json.is_file() else {}
                expected_policy = full_cfg["test"].get("hd95_empty_policy", "exclude")
                if (report.get("metric_version") == METRIC_VERSION
                        and (report.get("evaluation_protocol") or {}).get("hd95_empty_policy") == expected_policy):
                    print(f"[Resume] Test result already exists, skipped: {result_path}")
                    continue
            run_post_training_test(
                args,
                cfg["model_name"],
                checkpoint,
                result_name,
                prediction_dir_name,
            )


if __name__ == "__main__":
    main()
