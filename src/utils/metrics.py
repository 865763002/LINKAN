import numpy as np
import torch

METRIC_VERSION = "surface-hd95-v2"
EMPTY_POLICIES = ("exclude", "diagonal", "infinite")


def metric_spacing_from_cfg(cfg, ndim: int = 2):
    """Read metric spacing from config. Defaults to pixel spacing when omitted."""
    if not isinstance(cfg, dict):
        return None
    spacing = None
    for key in ("metric_spacing", "spacing", "pixel_spacing"):
        if key in cfg and cfg[key] not in (None, ""):
            spacing = cfg[key]
            break
    if spacing is None:
        return None
    return _normalize_spacing(spacing, ndim)


def _normalize_spacing(spacing, ndim: int) -> tuple[float, ...]:
    if spacing is None:
        return tuple(1.0 for _ in range(ndim))
    if isinstance(spacing, (int, float, np.number)):
        values = tuple(float(spacing) for _ in range(ndim))
    else:
        values = tuple(float(value) for value in spacing)
    if len(values) != ndim:
        raise ValueError(f"spacing must contain {ndim} value(s), got {values}")
    if not all(np.isfinite(value) and value > 0 for value in values):
        raise ValueError(f"spacing must be finite and positive, got {values}")
    return values


def _surface_voxels(mask: np.ndarray) -> np.ndarray:
    try:
        from scipy.ndimage import binary_erosion, generate_binary_structure
    except Exception as exc:
        raise RuntimeError("scipy is required to compute HD95.") from exc

    structure = generate_binary_structure(rank=mask.ndim, connectivity=1)
    eroded = binary_erosion(mask, structure=structure, border_value=0)
    return mask & (~eroded)


def _hd95_safe(pred_bool: np.ndarray, gt_bool: np.ndarray, spacing=None, empty_policy="exclude") -> float:
    """MedPy-compatible pooled surface HD95 (connectivity=1).

    Exclude: NaN for any empty mask, to be reported with coverage counts.
    Other policies: both empty=0; one empty=diagonal penalty or inf.
    The finite diagonal penalty is a protocol extension, not a MedPy distance.
    """
    if empty_policy not in EMPTY_POLICIES:
        raise ValueError(f"Unsupported HD95 empty policy: {empty_policy}")
    pred_bool = np.asarray(pred_bool).astype(bool)
    gt_bool = np.asarray(gt_bool).astype(bool)
    if pred_bool.shape != gt_bool.shape:
        raise ValueError(f"Prediction and target shapes differ: {pred_bool.shape} != {gt_bool.shape}")
    if pred_bool.ndim not in (2, 3) or not pred_bool.size:
        raise ValueError("HD95 requires a nonzero-sized 2D or 3D mask")
    spacing = _normalize_spacing(spacing, pred_bool.ndim)
    pred_nonempty = bool(np.any(pred_bool))
    gt_nonempty = bool(np.any(gt_bool))
    if empty_policy == "exclude" and (not pred_nonempty or not gt_nonempty):
        return float("nan")
    if not pred_nonempty and not gt_nonempty:
        return 0.0
    if pred_nonempty != gt_nonempty:
        if empty_policy == "infinite":
            return float("inf")
        extent = np.maximum(np.asarray(pred_bool.shape, dtype=np.float64) - 1.0, 0.0)
        physical_extent = extent * np.asarray(spacing, dtype=np.float64)
        return float(np.linalg.norm(physical_extent))
    try:
        from scipy.ndimage import distance_transform_edt
    except Exception as exc:
        raise RuntimeError("scipy is required to compute HD95.") from exc

    pred_surface = _surface_voxels(pred_bool)
    gt_surface = _surface_voxels(gt_bool)
    if not np.any(pred_surface) or not np.any(gt_surface):
        raise RuntimeError("Nonempty mask has no surface")

    gt_distance = distance_transform_edt(~gt_surface, sampling=spacing)
    pred_distance = distance_transform_edt(~pred_surface, sampling=spacing)
    pred_to_gt = gt_distance[pred_surface]
    gt_to_pred = pred_distance[gt_surface]
    distances = np.concatenate([pred_to_gt, gt_to_pred], axis=0)
    return float(np.percentile(distances, 95))


def summarize_hd95(values, pred_empty, gt_empty):
    """Summarize the declared empty policy, exposing excluded/failure counts."""
    values = np.asarray(values, dtype=float)
    pred_empty, gt_empty = np.asarray(pred_empty, dtype=bool), np.asarray(gt_empty, dtype=bool)
    if values.size == 0 or values.shape != pred_empty.shape or values.shape != gt_empty.shape:
        raise ValueError("HD95 summary requires equally sized nonempty arrays")
    if (np.isnan(values) & ~pred_empty & ~gt_empty).any() or (values < 0).any():
        raise ValueError("Unexpected invalid HD95; metric errors must not be silently dropped")
    nonempty = ~pred_empty & ~gt_empty
    mismatch = pred_empty ^ gt_empty
    valid = ~np.isnan(values)
    return {
        "hd95": float(values[valid].mean()) if valid.any() else None,
        "hd95_valid_n": int(valid.sum()),
        "hd95_nonempty_mean": float(values[nonempty].mean()) if nonempty.any() else None,
        "hd95_nonempty_n": int(nonempty.sum()),
        "hd95_both_empty_n": int((pred_empty & gt_empty).sum()),
        "hd95_one_empty_n": int(mismatch.sum()),
        "hd95_empty_pred_nonempty_gt_n": int((pred_empty & ~gt_empty).sum()),
        "hd95_nonempty_pred_empty_gt_n": int((~pred_empty & gt_empty).sum()),
        "hd95_infinite_n": int(np.isinf(values).sum()),
        "hd95_one_empty_contribution": (float(values[mismatch].sum() / values.size)
                                        if not np.isnan(values[mismatch]).any() else None),
    }


def segmentation_metrics(logits, target, threshold=0.5, eps=1e-6, spacing=None, compute_hd95=True, empty_policy="exclude"):
    """Compute batch-mean Dice, IoU, and HD95 from model logits."""
    prob = torch.sigmoid(logits)
    return segmentation_metrics_from_prob(
        prob,
        target,
        threshold=threshold,
        eps=eps,
        spacing=spacing,
        compute_hd95=compute_hd95,
        empty_policy=empty_policy,
    )


def segmentation_metrics_from_prob(prob, target, threshold=0.5, eps=1e-6, spacing=None, compute_hd95=True, empty_policy="exclude"):
    """Compute batch-mean Dice, IoU, and HD95 from probabilities in [0, 1]."""
    pred_bin = (prob > threshold).float()
    target = (target.float() > 0.5).float()

    intersection = (pred_bin * target).sum(dim=(1, 2, 3))
    pred_sum = pred_bin.sum(dim=(1, 2, 3))
    target_sum = target.sum(dim=(1, 2, 3))
    union = pred_sum + target_sum - intersection

    dice = (2 * intersection + eps) / (pred_sum + target_sum + eps)
    iou = (intersection + eps) / (union + eps)

    hd95 = float("nan")
    if compute_hd95:
        pred_np = pred_bin.detach().cpu().numpy()
        target_np = target.detach().cpu().numpy()
        hd_list = []
        for idx in range(pred_bin.shape[0]):
            hd_list.append(_hd95_safe(pred_np[idx, 0] > 0.5, target_np[idx, 0] > 0.5, spacing=spacing, empty_policy=empty_policy))
        valid_hd = [value for value in hd_list if not np.isnan(value)]
        hd95 = float(np.mean(valid_hd)) if valid_hd else float("nan")
    else:
        valid_hd = []

    return {
        "dice": dice.mean().item(),
        "iou": iou.mean().item(),
        "hd95": hd95,
        "hd95_n": len(valid_hd),
        "n": int(pred_bin.shape[0]),
    }


def segmentation_metrics_per_sample_from_prob(prob, target, threshold=0.5, eps=1e-6, spacing=None, compute_hd95=True, empty_policy="exclude"):
    """Compute Dice, IoU, and HD95 for each sample in a batch."""
    pred_bin = (prob > threshold).float()
    target = (target.float() > 0.5).float()

    intersection = (pred_bin * target).sum(dim=(1, 2, 3))
    pred_sum = pred_bin.sum(dim=(1, 2, 3))
    target_sum = target.sum(dim=(1, 2, 3))
    union = pred_sum + target_sum - intersection

    dice = (2 * intersection + eps) / (pred_sum + target_sum + eps)
    iou = (intersection + eps) / (union + eps)

    if compute_hd95:
        pred_np = pred_bin.detach().cpu().numpy()
        target_np = target.detach().cpu().numpy()
        hd_list = []
        for idx in range(pred_bin.shape[0]):
            hd_list.append(_hd95_safe(pred_np[idx, 0] > 0.5, target_np[idx, 0] > 0.5, spacing=spacing, empty_policy=empty_policy))
    else:
        hd_list = [float("nan") for _ in range(pred_bin.shape[0])]

    return [
        {
            "dice": float(dice[idx].item()),
            "iou": float(iou[idx].item()),
            "hd95": float(hd_list[idx]),
        }
        for idx in range(pred_bin.shape[0])
    ]
