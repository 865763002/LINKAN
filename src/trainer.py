import csv
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from itertools import repeat
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import SalObjDataset, collect_paired_dirs, make_transform
from .models import build_loss, build_model
from .utils.metrics import _hd95_safe, bootstrap_metric_statistics, metric_spacing_from_cfg
from .utils.runtime import count_parameters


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


def _path(project_root, value):
    path = Path(value)
    return path if path.is_absolute() else Path(project_root) / path


def _collect_training_samples(cfg, project_root):
    data_root = _path(project_root, cfg["data_root"])
    return collect_paired_dirs(
        str(data_root / cfg.get("img_subdir", "images")),
        str(data_root / cfg.get("label_subdir", "labels")),
        cfg["image_ext"],
        cfg.get("label_ext"),
        manifest_path=str(_path(project_root, cfg["train_manifest"])) if cfg.get("train_manifest") else None,
    )


def _collect_test_samples(train_cfg, test_cfg, project_root):
    return collect_paired_dirs(
        str(_path(project_root, test_cfg["test_image_dir"])),
        str(_path(project_root, test_cfg["test_label_dir"])),
        train_cfg["image_ext"],
        train_cfg.get("label_ext"),
        manifest_path=str(_path(project_root, test_cfg["test_manifest"])) if test_cfg.get("test_manifest") else None,
    )


def make_loader(images, labels, cfg, train=False):
    dataset = SalObjDataset(images, labels, make_transform(cfg, train=train))
    workers = int(cfg.get("num_workers", 0))
    kwargs = {
        "dataset": dataset,
        "batch_size": int(cfg["batch_size"]),
        "shuffle": bool(cfg.get("shuffle", True)) if train else False,
        "num_workers": workers,
        "drop_last": bool(cfg.get("drop_last", True)) if train else False,
        "pin_memory": bool(cfg.get("pin_memory", True)) and torch.cuda.is_available(),
        "persistent_workers": bool(cfg.get("persistent_workers", False)) and workers > 0,
    }
    if workers > 0:
        kwargs["prefetch_factor"] = max(1, int(cfg.get("prefetch_factor", 2)))
    return DataLoader(**kwargs)


def primary_logits(output):
    if isinstance(output, dict) and torch.is_tensor(output.get("main")):
        return output["main"]
    raise TypeError("LINKAN must return a dictionary containing the main logits.")


def _overlap_metrics(logits, labels, threshold):
    predictions = (torch.sigmoid(logits) > threshold).float()
    targets = (labels > 0.5).float()
    intersection = (predictions * targets).sum(dim=(1, 2, 3))
    prediction_sum = predictions.sum(dim=(1, 2, 3))
    target_sum = targets.sum(dim=(1, 2, 3))
    eps = 1e-6
    dice = (2.0 * intersection + eps) / (prediction_sum + target_sum + eps)
    iou = (intersection + eps) / (prediction_sum + target_sum - intersection + eps)
    return dice, iou


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    dice_values, iou_values = [], []
    for batch in loader:
        images = batch["image"].float().to(device, non_blocking=device.type == "cuda")
        labels = batch["label"].float().to(device, non_blocking=device.type == "cuda")
        dice, iou = _overlap_metrics(primary_logits(model(images)), labels, threshold)
        dice_values.extend(dice.cpu().tolist())
        iou_values.extend(iou.cpu().tolist())
    return {"dice": float(np.mean(dice_values)), "iou": float(np.mean(iou_values)), "hd95": float("nan")}


def build_optimizer(model, cfg):
    optimizer_cfg = cfg["optimizer"]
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
    raise ValueError(f"Unsupported scheduler: {scheduler_type}")


def _save_checkpoint(path, model, optimizer, scheduler, epoch, metrics, bundle):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "epoch": int(epoch),
            "metrics": metrics,
            "train_config": bundle["train"],
            "dataset_name": bundle["name"],
            "config_source": bundle["source"],
        },
        path,
    )


def _save_training_curves(log_path, output_path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[Warning] Training curve was not saved: {exc}")
        return
    with open(log_path, "r", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return
    epochs = [int(row["epoch"]) for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    for axis, key, title in zip(
        axes,
        ("loss", "val_dice", "val_iou"),
        ("Train Loss", "Validation Dice", "Validation IoU"),
    ):
        axis.plot(epochs, [float(row[key]) for row in rows])
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def train_model(bundle, project_root, device, output_root="outputs", run_name=None, resume=False, max_train_batches=None):
    cfg = bundle["train"]
    images, labels = _collect_training_samples(cfg, project_root)
    if not images:
        raise RuntimeError(f"No training samples found under {cfg['data_root']}")
    validation = cfg["validation"]
    split = split_train_val(images, labels, validation["ratio"], validation["seed"])
    train_loader = make_loader(split[0], split[1], cfg, train=True)
    val_loader = make_loader(split[2], split[3], cfg, train=False)

    output_root = _path(project_root, output_root)
    run_name = run_name or f"linkan_{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = output_root / bundle["name"] / run_name
    if run_dir.exists() and not resume:
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    if resume and not run_dir.is_dir():
        raise FileNotFoundError(f"Cannot resume missing run directory: {run_dir}")
    checkpoint_dir = run_dir / "checkpoints"
    reports_dir = run_dir / "reports"
    curves_dir = run_dir / "curves"
    for directory in (checkpoint_dir, reports_dir, curves_dir):
        directory.mkdir(parents=True, exist_ok=resume)

    model = build_model(cfg).to(device)
    criterion = build_loss(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    total_parameters, trainable_parameters = count_parameters(model)
    print(f"Parameters: total={total_parameters:,}, trainable={trainable_parameters:,}")

    run_config_path = reports_dir / "run_config.json"
    if not run_config_path.exists():
        with open(run_config_path, "x", encoding="utf-8") as stream:
            json.dump(bundle, stream, indent=2, ensure_ascii=False)

    fields = [
        "epoch", "loss", "loss_main", "loss_aux_d2", "loss_aux_d3", "loss_edge", "loss_coarse",
        "active_weight_main", "active_weight_aux_d2", "active_weight_aux_d3", "active_weight_edge",
        "active_weight_coarse", "active_weight_sum", "loss_scale", "val_dice", "val_iou", "val_hd95", "lr",
    ]
    log_path = reports_dir / "training_log.csv"
    if not log_path.exists():
        with open(log_path, "x", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=fields).writeheader()

    best_path = checkpoint_dir / "linkan_best.pth"
    last_path = checkpoint_dir / "linkan_last.pth"
    resume_path = checkpoint_dir / "linkan_resume.pth"
    start_epoch, best_dice, best_epoch = 1, -1.0, 0
    if resume:
        candidates = [path for path in (resume_path, last_path) if path.is_file()]
        if not candidates:
            raise FileNotFoundError(f"No resume checkpoint found in {checkpoint_dir}")
        checkpoint = max(
            (torch.load(path, map_location=device, weights_only=False) for path in candidates),
            key=lambda item: int(item.get("epoch", 0)),
        )
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        if best_path.is_file():
            best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
            best_dice = float((best_checkpoint.get("metrics") or {}).get("dice", -1.0))
            best_epoch = int(best_checkpoint.get("epoch", 0))
        print(f"Resuming at epoch {start_epoch}.")

    threshold = float(validation.get("threshold", 0.5))
    loss_names = ("main", "aux_d2", "aux_d3", "edge", "coarse")
    last_metrics = None
    for epoch in range(start_epoch, int(cfg["epochs"]) + 1):
        model.train()
        tracked = ["total", *loss_names, *(f"active_weight_{name}" for name in loss_names), "active_weight_sum", "loss_scale"]
        values = {name: [] for name in tracked}
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg['epochs']}", unit="batch")
        for batch_index, batch in enumerate(progress):
            inputs = batch["image"].float().to(device, non_blocking=device.type == "cuda")
            targets = batch["label"].float().to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            total, components = criterion(model(inputs), targets)
            total.backward()
            optimizer.step()
            for name in tracked:
                values[name].append(float(components[name].detach()))
            progress.set_postfix(loss=f"{float(total.detach()):.4f}")
            if max_train_batches is not None and batch_index + 1 >= int(max_train_batches):
                break

        last_metrics = evaluate(model, val_loader, device, threshold)
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(last_metrics["dice"])
            else:
                scheduler.step()
        if last_metrics["dice"] > best_dice:
            best_dice, best_epoch = last_metrics["dice"], epoch
            _save_checkpoint(best_path, model, optimizer, scheduler, epoch, last_metrics, bundle)
        if epoch == int(cfg["epochs"]):
            _save_checkpoint(last_path, model, optimizer, scheduler, epoch, last_metrics, bundle)
        elif epoch % max(1, int(cfg.get("resume_checkpoint_interval", 10))) == 0:
            _save_checkpoint(resume_path, model, optimizer, scheduler, epoch, last_metrics, bundle)

        row = {
            "epoch": epoch,
            "loss": float(np.mean(values["total"])),
            "val_dice": last_metrics["dice"],
            "val_iou": last_metrics["iou"],
            "val_hd95": last_metrics["hd95"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        row.update({f"loss_{name}": float(np.mean(values[name])) for name in loss_names})
        row.update({f"active_weight_{name}": float(np.mean(values[f"active_weight_{name}"])) for name in loss_names})
        row["active_weight_sum"] = float(np.mean(values["active_weight_sum"]))
        row["loss_scale"] = float(np.mean(values["loss_scale"]))
        with open(log_path, "a", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=fields).writerow(row)
        if epoch % max(1, int(cfg.get("curve_update_interval", 1))) == 0:
            _save_training_curves(log_path, curves_dir / "training_curves.png")
        print(f"Epoch {epoch}: loss={row['loss']:.4f}, dice={last_metrics['dice']:.4f}, iou={last_metrics['iou']:.4f}")

    with open(reports_dir / "summary.json", "w", encoding="utf-8") as stream:
        json.dump(
            {
                "best_epoch": best_epoch,
                "best_dice": best_dice,
                "last_metrics": last_metrics,
                "best_checkpoint": str(best_path.relative_to(project_root)),
                "last_checkpoint": str(last_path.relative_to(project_root)),
            },
            stream,
            indent=2,
        )
    return {"run_dir": run_dir, "best_checkpoint": best_path, "last_checkpoint": last_path}


def _load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint object: {type(checkpoint).__name__}")
    for key in ("model_state_dict", "state_dict", "model"):
        if isinstance(checkpoint.get(key), dict):
            state = checkpoint[key]
            break
    else:
        state = checkpoint
    if state and all(str(key).startswith("module.") for key in state):
        state = {str(key)[7:]: value for key, value in state.items()}
    return checkpoint, state


def _finite_mean(values):
    finite = [value for value in values if np.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def test_model(
    bundle,
    project_root,
    device,
    checkpoint_path,
    result_dir=None,
    max_saved_predictions=20,
    save_all_predictions=False,
    hd95_workers=None,
):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path(project_root) / checkpoint_path
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint, state = _load_checkpoint(checkpoint_path, device)
    train_cfg = dict(bundle["train"])
    saved_train = checkpoint.get("train_config")
    if isinstance(saved_train, dict):
        data_keys = {key: train_cfg.get(key) for key in ("data_root", "train_manifest", "image_ext", "label_ext")}
        train_cfg.update(saved_train)
        train_cfg.update({key: value for key, value in data_keys.items() if value is not None})

    model = build_model(train_cfg).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    total_parameters, trainable_parameters = count_parameters(model)
    print(f"Parameters: total={total_parameters:,}, trainable={trainable_parameters:,}")

    test_cfg = dict(bundle["test"])
    images, labels = _collect_test_samples(train_cfg, test_cfg, project_root)
    if not images:
        raise RuntimeError("Test set is empty.")
    eval_cfg = dict(train_cfg)
    eval_cfg.update({key: test_cfg[key] for key in ("resize", "crop", "normalize") if key in test_cfg})
    dataset = SalObjDataset(images, labels, make_transform(eval_cfg, train=False))
    workers = int(test_cfg.get("num_workers", 0))
    loader_kwargs = {
        "dataset": dataset,
        "batch_size": int(test_cfg.get("batch_size", 16)),
        "shuffle": False,
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": bool(test_cfg.get("persistent_workers", False)) and workers > 0,
    }
    if workers > 0:
        loader_kwargs["prefetch_factor"] = max(1, int(test_cfg.get("prefetch_factor", 2)))
    loader = DataLoader(**loader_kwargs)

    if result_dir is None:
        run_dir = checkpoint_path.parent.parent if checkpoint_path.parent.name == "checkpoints" else checkpoint_path.parent
        result_dir = run_dir / f"test_{checkpoint_path.stem}"
    else:
        result_dir = _path(project_root, result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = result_dir / "predictions"
    save_limit = len(dataset) if save_all_predictions else max(0, int(max_saved_predictions))
    if save_limit:
        prediction_dir.mkdir(exist_ok=True)

    threshold = float(test_cfg.get("threshold", 0.5))
    spacing = metric_spacing_from_cfg(eval_cfg, ndim=2)
    hd95_workers = hd95_workers or max(1, min(8, (os.cpu_count() or 1) - 1 or 1))
    rows, dice_values, iou_values, hd95_values = [], [], [], []
    sample_index = 0
    with ThreadPoolExecutor(max_workers=int(hd95_workers), thread_name_prefix="hd95") as pool:
        with torch.no_grad():
            for batch in tqdm(loader, desc="Test", unit="batch"):
                tensors = batch["image"].float().to(device, non_blocking=device.type == "cuda")
                probabilities = torch.sigmoid(primary_logits(model(tensors)))[:, 0].cpu().numpy()
                predictions = (probabilities > threshold).astype(np.uint8)
                targets = (batch["label"][:, 0].numpy() > 0.5).astype(np.uint8)
                pred_bool, target_bool = predictions.astype(bool), targets.astype(bool)
                intersection = np.logical_and(pred_bool, target_bool).sum(axis=(1, 2))
                pred_sum = pred_bool.sum(axis=(1, 2))
                target_sum = target_bool.sum(axis=(1, 2))
                eps = 1e-6
                batch_dice = (2.0 * intersection + eps) / (pred_sum + target_sum + eps)
                batch_iou = (intersection + eps) / (pred_sum + target_sum - intersection + eps)
                batch_hd95 = list(pool.map(_hd95_safe, pred_bool, target_bool, repeat(spacing)))
                for offset, (prediction, dice, iou, distance) in enumerate(
                    zip(predictions, batch_dice, batch_iou, batch_hd95)
                ):
                    image_name = Path(batch["image_path"][offset]).name
                    dice, iou, distance = float(dice), float(iou), float(distance)
                    dice_values.append(dice)
                    iou_values.append(iou)
                    hd95_values.append(distance)
                    rows.append(
                        {
                            "dataset": bundle["name"],
                            "method": "LINKAN",
                            "sample_index": sample_index,
                            "image_name": image_name,
                            "dice": dice,
                            "iou": iou,
                            "hd95": distance,
                            "pred_empty": int(prediction.sum()) == 0,
                            "gt_empty": int(targets[offset].sum()) == 0,
                        }
                    )
                    if sample_index < save_limit:
                        cv2.imwrite(str(prediction_dir / f"{sample_index:05d}_{Path(image_name).stem}.png"), prediction * 255)
                    sample_index += 1

    metrics = {
        "dataset": bundle["name"],
        "checkpoint": checkpoint_path.name,
        "samples": len(rows),
        "dice": float(np.mean(dice_values)),
        "iou": float(np.mean(iou_values)),
        "hd95": _finite_mean(hd95_values),
        "threshold": threshold,
        "metric_spacing": spacing,
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
    }
    bootstrap_summary, bootstrap_distributions = bootstrap_metric_statistics(
        {
            "dice": dice_values,
            "iou": iou_values,
            "hd95": hd95_values,
        },
        repeats=int(test_cfg.get("bootstrap_repeats", 1000)),
        seed=int(test_cfg.get("bootstrap_seed", 42)),
        dataset=bundle["name"],
    )
    metrics["bootstrap"] = bootstrap_summary
    with open(result_dir / "test_metrics.json", "w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2, ensure_ascii=False)
    with open(result_dir / "sample_metrics.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(result_dir / "bootstrap_distributions.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["bootstrap_id", "dice", "iou", "hd95"])
        writer.writeheader()
        for bootstrap_id in range(bootstrap_summary["bootstrap_repeats"]):
            writer.writerow(
                {
                    "bootstrap_id": bootstrap_id,
                    **{
                        name: bootstrap_distributions[name][bootstrap_id]
                        for name in ("dice", "iou", "hd95")
                    },
                }
            )
    with open(result_dir / "bootstrap_summary.json", "w", encoding="utf-8") as stream:
        json.dump(bootstrap_summary, stream, indent=2, ensure_ascii=False)
    print(f"Dice={metrics['dice']:.4f}, IoU={metrics['iou']:.4f}, HD95={metrics['hd95']:.4f}")
    print(
        "Bootstrap (mean±std): "
        + ", ".join(
            f"{name.upper()}={values['bootstrap_mean']:.4f}±{values['bootstrap_std']:.4f}"
            for name, values in bootstrap_summary["metrics"].items()
        )
    )
    print(f"Results: {result_dir}")
    return metrics


__all__ = ["evaluate", "primary_logits", "split_train_val", "test_model", "train_model"]
