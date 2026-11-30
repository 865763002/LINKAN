"""Validate external polyp cohorts and reuse the recorded CVC evaluation protocol."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from src import PROJECT_ROOT
from src.utils.experiment import file_sha256


EXTERNAL_DATASETS = {"kvasir": 1000, "etis": 196}
PREPARATION_VERSION = "polyp-external-v1"


def rgb_digest(image):
    image = np.ascontiguousarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected uint8 RGB pixels")
    digest = hashlib.sha256()
    digest.update(str(image.shape).encode("utf-8"))
    digest.update(image.tobytes())
    return digest.hexdigest()


def load_external_pairs(data_root, name):
    """Verify all files against the portable manifest before returning any pairs."""
    if name not in EXTERNAL_DATASETS:
        raise ValueError(f"Unsupported external dataset: {name}")
    base = Path(data_root).resolve() / name
    manifest_path = base / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    expected = EXTERNAL_DATASETS[name]
    if (manifest.get("preparation_version") != PREPARATION_VERSION
            or manifest.get("dataset") != name or manifest.get("split") != "external_test"
            or manifest.get("samples") != expected):
        raise ValueError(f"Invalid external cohort identity or size: {manifest_path}")
    quality = manifest.get("quality_control") or {}
    audit = manifest.get("cvc_overlap_audit") or {}
    archive = manifest.get("source_archive") or {}
    if (quality.get("status") != "pass"
            or any(quality.get(key) != 0 for key in ("empty_masks", "full_masks", "shape_mismatches"))
            or audit.get("exact_overlap_count") != 0
            or not audit.get("cvc_images_checked") or not audit.get("cvc_image_files_signature")
            or not archive.get("name") or not archive.get("sha256")):
        raise ValueError(f"Missing or failed external data QC/provenance: {manifest_path}")
    conversion = manifest.get("conversion") or {}
    if (conversion.get("mask_threshold") != ">127" or conversion.get("resize") is not None
            or conversion.get("border_cleanup") is not False):
        raise ValueError(f"Unexpected external conversion protocol: {manifest_path}")
    records = manifest.get("pairs")
    if not isinstance(records, list) or len(records) != expected:
        raise ValueError(f"Expected {expected} manifest pairs: {manifest_path}")
    ids = [record.get("sample_id") for record in records]
    if (any(not isinstance(key, str) or not key or key in {".", ".."}
            or any(char in key for char in "/\\:") for key in ids)
            or len(set(ids)) != expected):
        raise ValueError(f"Invalid or duplicate sample IDs: {manifest_path}")
    expected_files = {f"{key}.png" for key in ids}
    for directory in (base / "test" / "images", base / "test" / "labels"):
        actual = {path.name for path in directory.iterdir() if path.is_file()}
        if actual != expected_files:
            raise ValueError(f"External file inventory differs from manifest: {directory}")
    images, labels = [], []
    for record in records:
        key = record["sample_id"]
        image_path = base / "test" / "images" / f"{key}.png"
        label_path = base / "test" / "labels" / f"{key}.png"
        for path, field in ((image_path, "image_sha256"), (label_path, "label_sha256")):
            if file_sha256(path) != record.get(field):
                raise ValueError(f"External file SHA256 mismatch: {path}")
        with Image.open(image_path) as source:
            if source.mode != "RGB" or source.format != "PNG":
                raise ValueError(f"Expected lossless RGB PNG: {image_path}")
            image = np.asarray(source)
        with Image.open(label_path) as source:
            if source.mode != "L" or source.format != "PNG":
                raise ValueError(f"Expected grayscale mask PNG: {label_path}")
            mask = np.asarray(source)
        shape = (record.get("height"), record.get("width"))
        if image.shape[:2] != shape or mask.shape != shape:
            raise ValueError(f"External image/mask shape mismatch: {key}")
        if rgb_digest(image) != record.get("rgb_sha256"):
            raise ValueError(f"External RGB SHA256 mismatch: {image_path}")
        if not np.isin(mask, (0, 255)).all():
            raise ValueError(f"External mask is not binary 0/255: {label_path}")
        foreground = int(np.count_nonzero(mask))
        if not 0 < foreground < mask.size or foreground != record.get("foreground_pixels"):
            raise ValueError(f"Invalid external foreground count: {label_path}")
        images.append(str(image_path))
        labels.append(str(label_path))
    provenance = {"manifest_path": str(manifest_path), "manifest_sha256": file_sha256(manifest_path),
                  **{key: manifest[key] for key in
                     ("preparation_version", "source_archive", "quality_control", "cvc_overlap_audit")}}
    return images, labels, provenance


def _spatial_size(value, field, optional=False):
    if optional and value is None:
        return None
    values = [value, value] if isinstance(value, int) and not isinstance(value, bool) else value
    if (not isinstance(values, (list, tuple)) or len(values) != 2
            or any(isinstance(item, bool) or not isinstance(item, int) or item < 1 for item in values)):
        raise ValueError(f"Invalid recorded CVC {field}: {value!r}")
    return list(values)


def source_evaluation_protocol(saved_cfg, source_dataset):
    """Resolve source-run settings only; never infer them from current YAML defaults."""
    if not isinstance(saved_cfg, dict):
        raise ValueError("External evaluation requires the CVC run_config.json or effective_config")
    metadata = saved_cfg.get("_run_metadata") or {}
    sources = [value for value in (metadata.get("dataset_name"), saved_cfg.get("dataset_name")) if value]
    if source_dataset != "cvc" or not sources or any(value != "cvc" for value in sources):
        raise ValueError("External evaluation requires a checkpoint recorded as trained on cvc")
    saved_test = metadata.get("test") or {}
    protocol = {}
    for field in ("resize", "crop", "normalize"):
        if field not in saved_test and field not in saved_cfg:
            raise ValueError(f"Missing recorded CVC {field}; do not guess historical preprocessing")
        protocol[field] = copy.deepcopy(saved_test[field] if field in saved_test else saved_cfg[field])
    protocol["resize"] = _spatial_size(protocol["resize"], "resize")
    protocol["crop"] = _spatial_size(protocol["crop"], "crop", optional=True)
    if not isinstance(protocol["normalize"], (bool, dict)):
        raise ValueError("Invalid recorded CVC normalize setting")
    threshold = saved_test.get("threshold", (saved_cfg.get("validation") or {}).get("threshold"))
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError("Missing or invalid recorded CVC inference threshold")
    protocol["threshold"] = float(threshold)
    protocol["hd95_empty_policy"] = saved_test.get("hd95_empty_policy", "exclude")
    if protocol["hd95_empty_policy"] not in {"exclude", "diagonal", "infinite"}:
        raise ValueError("Invalid recorded CVC HD95 empty-mask policy")
    spacing = next((settings[key] for settings in (saved_test, saved_cfg)
                    for key in ("metric_spacing", "spacing", "pixel_spacing")
                    if settings.get(key) is not None), (1.0, 1.0))
    spacing = [spacing, spacing] if isinstance(spacing, (int, float)) else spacing
    if (not isinstance(spacing, (list, tuple)) or len(spacing) != 2
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) or value <= 0 for value in spacing)):
        raise ValueError("Invalid recorded CVC metric spacing")
    protocol["metric_spacing"] = list(spacing)
    return protocol


def main():
    parser = argparse.ArgumentParser(description="Verify transferred external cohorts without reading raw archives.")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--datasets", nargs="+", choices=EXTERNAL_DATASETS, default=list(EXTERNAL_DATASETS))
    args = parser.parse_args()
    for name in args.datasets:
        images, _, provenance = load_external_pairs(args.data_root, name)
        print(f"[PASS] {name}: {len(images)} pairs; manifest_sha256={provenance['manifest_sha256']}", flush=True)


if __name__ == "__main__":
    main()
