"""Portable data identity and JSON provenance for independent training runs."""

import hashlib
import json
import math
from pathlib import Path

from src import PROJECT_ROOT


DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def paired_data_signature(images, labels):
    if len(images) != len(labels) or not images:
        raise ValueError("Data signature requires nonempty paired lists")
    records = sorted((Path(image).name, file_sha256(image), Path(label).name, file_sha256(label))
                     for image, label in zip(images, labels))
    if len({record[0] for record in records}) != len(records):
        raise ValueError("Duplicate image names in data signature")
    return hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "Infinity" if value > 0 else "-Infinity" if value < 0 else None
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(value), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
