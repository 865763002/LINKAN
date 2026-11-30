"""Verify surface HD95 against MedPy/brute force and diagnose saved per-image metrics."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from medpy.metric.binary import hd95 as medpy_hd95
from scipy.ndimage import binary_erosion, generate_binary_structure
from scipy.spatial.distance import cdist

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.experiment import write_json
from src.utils.metrics import METRIC_VERSION, _hd95_safe


def brute_force_hd95(pred, target, spacing):
    structure = generate_binary_structure(pred.ndim, 1)
    points = [np.argwhere(mask ^ binary_erosion(mask, structure=structure, border_value=0))
              * np.asarray(spacing) for mask in (pred, target)]
    distances = cdist(*points)
    return float(np.percentile(np.r_[distances.min(axis=1), distances.min(axis=0)], 95))


def validate_hd95():
    rng = np.random.default_rng(1234)
    cases = []
    for shape, spacing in [((19, 23), (1, 1)), ((19, 23), (0.7, 2.3)),
                           ((7, 9, 11), (3.0, 0.7, 1.2))]:
        for _ in range(20):
            cases.append((rng.random(shape) > 0.8, rng.random(shape) > 0.85, spacing))
        full = np.ones(shape, dtype=bool)
        cases.append((full, full, spacing))
    point1, point2 = np.zeros((12, 12), bool), np.zeros((12, 12), bool)
    point1[2, 2], point2[5, 6] = True, True
    assert _hd95_safe(point1, point2) == 5.0
    cases.append((point1, point2, (2, 0.5)))
    box = np.zeros((32, 32), bool)
    box[3:27, 3:27] = True
    hole = box.copy()
    hole[10:22, 10:22] = False
    island = box.copy()
    island[0, 0] = True
    cases.extend([(box, hole, (1, 1)), (box, island, (1, 1)),
                  (box, np.roll(box, 2, axis=0), (1, 1))])
    errors = []
    for pred, target, spacing in cases:
        actual = _hd95_safe(pred, target, spacing=spacing)
        expected = medpy_hd95(pred, target, voxelspacing=spacing, connectivity=1)
        brute = brute_force_hd95(pred, target, spacing)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual, brute, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual, _hd95_safe(target, pred, spacing), rtol=0, atol=1e-12)
        errors.append(max(abs(actual - expected), abs(actual - brute)))
    empty = np.zeros_like(point1)
    assert np.isnan(_hd95_safe(empty, point1))
    assert np.isnan(_hd95_safe(empty, empty))
    assert np.isinf(_hd95_safe(empty, point1, empty_policy="infinite"))
    np.testing.assert_allclose(_hd95_safe(empty, point1, empty_policy="diagonal"), np.hypot(11, 11))
    return {"status": "PASS", "nonempty_cases": len(cases), "max_absolute_error": max(errors),
            "references": ["MedPy hd95(connectivity=1)", "brute-force surface nearest distances"],
            "scope": "synthetic geometry, 2D/3D, anisotropic spacing, holes, islands, full masks, empty policies"}


def _flag(row, name):
    value = row.get(name)
    if value is None or str(value).lower() not in {"true", "false", "0", "1"}:
        raise ValueError(f"Missing/invalid {name}; empty diagnostics are required")
    return str(value).lower() in {"true", "1"}


def audit_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty sample metrics: {path}")
    values = np.array([float(row["hd95"]) for row in rows])
    pred_empty = np.array([_flag(row, "pred_empty") for row in rows])
    gt_empty = np.array([_flag(row, "gt_empty") for row in rows])
    valid = ~pred_empty & ~gt_empty
    if not np.isfinite(values[valid]).all():
        raise ValueError(f"Invalid HD95 for nonempty pairs in {path}")
    finite = np.isfinite(values)
    mismatch = pred_empty ^ gt_empty
    top = sorted((dict(image_name=row.get("image_name"), hd95=float(value),
                       pred_empty=bool(pe), gt_empty=bool(ge))
                  for row, value, pe, ge in zip(rows, values, pred_empty, gt_empty) if np.isfinite(value)),
                 key=lambda row: row["hd95"], reverse=True)[:10]
    return {"path": str(path), "n": len(rows), "nonempty_pairs": int(valid.sum()),
            "one_empty_n": int(mismatch.sum()), "both_empty_n": int((pred_empty & gt_empty).sum()),
            "saved_finite_mean": float(values[finite].mean()) if finite.any() else None,
            "nonempty_mean": float(values[valid].mean()) if valid.any() else None,
            "one_empty_contribution_to_saved_mean": (float(values[mismatch].sum() / len(rows))
                                                       if np.isfinite(values).all() else None),
            "nonempty_percentiles_50_90_95_99": (np.percentile(values[valid], [50, 90, 95, 99]).tolist()
                                                if valid.any() else None),
            "largest_saved_values": top,
            "scope": "saved CSV diagnostics only; no inference or prediction-mask recomputation"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-metrics", nargs="+", type=Path)
    parser.add_argument("--root", type=Path, help="Recursively inspect sample_metrics_best.csv under this root")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/hd95_audit.json")
    args = parser.parse_args()
    validation = validate_hd95()
    paths = set(args.sample_metrics or [])
    if args.root:
        paths.update(args.root.rglob("sample_metrics_best.csv"))
        if not paths:
            raise SystemExit(f"No sample_metrics_best.csv found under {args.root}")
    audits = [audit_csv(path) for path in sorted(paths)]
    write_json(args.output, {"metric_version": METRIC_VERSION, "validation": validation, "saved_results": audits})
    print(f"PASS: {validation['nonempty_cases']} geometries; max error={validation['max_absolute_error']:.3g}")
    for audit in audits:
        print(f"{audit['path']}: n={audit['n']}, one_empty={audit['one_empty_n']}, "
              f"saved_mean={audit['saved_finite_mean']}, nonempty_mean={audit['nonempty_mean']}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
