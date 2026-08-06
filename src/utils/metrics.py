import numpy as np


PAPER_METRICS = ("dice", "iou", "hd95")
PAPER_DATASET_POSITIONS = {
    "cvc": 0,
    "busi": 1,
    "glas": 2,
    "brisc": 3,
    "isic": 4,
}


def _finite_mean_rows(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    counts = finite.sum(axis=1)
    sums = np.where(finite, values, 0.0).sum(axis=1)
    return np.divide(
        sums,
        counts,
        out=np.full(sums.shape, np.nan, dtype=np.float64),
        where=counts > 0,
    )


def bootstrap_metric_statistics(metric_values, repeats=1000, seed=42, dataset=None):
    """Paper-exact with-replacement Bootstrap over per-image test metrics."""
    repeats = int(repeats)
    seed = int(seed)
    if repeats < 1:
        raise ValueError("bootstrap repeats must be at least 1")

    arrays = {
        name: np.asarray(metric_values[name], dtype=np.float64)
        for name in PAPER_METRICS
    }
    lengths = {values.size for values in arrays.values()}
    if len(lengths) != 1:
        raise ValueError("Dice, IoU, and HD95 must contain the same number of samples.")
    sample_count = lengths.pop()
    if sample_count < 1:
        raise ValueError("Bootstrap requires at least one test sample.")

    dataset_key = str(dataset or "").strip().lower()
    if dataset_key not in PAPER_DATASET_POSITIONS:
        available = ", ".join(PAPER_DATASET_POSITIONS)
        raise ValueError(f"Unsupported Bootstrap dataset '{dataset}'. Available: {available}")
    dataset_position = PAPER_DATASET_POSITIONS[dataset_key]
    generator = np.random.default_rng(np.random.SeedSequence([seed, dataset_position]))
    indices = generator.integers(
        0,
        sample_count,
        size=(repeats, sample_count),
        dtype=np.int64,
    )
    distributions = {
        name: _finite_mean_rows(values[indices])
        for name, values in arrays.items()
    }
    summary = {
        "sample_count": sample_count,
        "bootstrap_repeats": repeats,
        "seed": seed,
        "seed_sequence_entropy": [seed, dataset_position],
        "dataset": dataset_key,
        "sampling": "with_replacement",
        "metrics": {},
    }
    for name, values in arrays.items():
        finite_values = values[np.isfinite(values)]
        distribution = distributions[name]
        finite_distribution = distribution[np.isfinite(distribution)]
        summary["metrics"][name] = {
            "full_test_mean": float(finite_values.mean()) if finite_values.size else float("nan"),
            "bootstrap_mean": float(finite_distribution.mean()) if finite_distribution.size else float("nan"),
            "bootstrap_std": float(np.std(finite_distribution, ddof=1))
            if finite_distribution.size > 1
            else 0.0,
            "bootstrap_ci95_low": float(np.percentile(finite_distribution, 2.5))
            if finite_distribution.size
            else float("nan"),
            "bootstrap_ci95_high": float(np.percentile(finite_distribution, 97.5))
            if finite_distribution.size
            else float("nan"),
        }
    return summary, distributions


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
    if isinstance(spacing, (int, float)):
        return tuple(float(spacing) for _ in range(ndim))
    values = tuple(float(value) for value in spacing)
    if len(values) != ndim:
        raise ValueError(f"spacing must contain {ndim} value(s), got {values}")
    return values


def _surface_voxels(mask: np.ndarray) -> np.ndarray:
    try:
        from scipy.ndimage import binary_erosion, generate_binary_structure
    except Exception as exc:
        raise RuntimeError("scipy is required to compute HD95.") from exc

    structure = generate_binary_structure(rank=mask.ndim, connectivity=1)
    eroded = binary_erosion(mask, structure=structure, border_value=0)
    return mask & (~eroded)


def _hd95_safe(pred_bool: np.ndarray, gt_bool: np.ndarray, spacing=None) -> float:
    """Compute symmetric surface HD95 with explicit empty-mask handling."""
    pred_bool = np.asarray(pred_bool).astype(bool)
    gt_bool = np.asarray(gt_bool).astype(bool)
    if pred_bool.shape != gt_bool.shape:
        raise ValueError(f"Prediction and target shapes differ: {pred_bool.shape} != {gt_bool.shape}")
    spacing = _normalize_spacing(spacing, pred_bool.ndim)
    pred_nonempty = bool(np.any(pred_bool))
    gt_nonempty = bool(np.any(gt_bool))
    if not pred_nonempty and not gt_nonempty:
        return 0.0
    if pred_nonempty != gt_nonempty:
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
        return float("nan")

    gt_distance = distance_transform_edt(~gt_surface, sampling=spacing)
    pred_distance = distance_transform_edt(~pred_surface, sampling=spacing)
    pred_to_gt = gt_distance[pred_surface]
    gt_to_pred = pred_distance[gt_surface]
    distances = np.concatenate([pred_to_gt, gt_to_pred], axis=0)
    return float(np.percentile(distances, 95))


__all__ = [
    "PAPER_DATASET_POSITIONS",
    "PAPER_METRICS",
    "_hd95_safe",
    "bootstrap_metric_statistics",
    "metric_spacing_from_cfg",
]
