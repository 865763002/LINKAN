import copy
import os
from pathlib import Path

import yaml


SUPPORTED_CONFIGS = {
    "busi": "configs/busi.yaml",
    "glas": "configs/glas.yaml",
    "cvc": "configs/cvc.yaml",
    "cvc-clinicdb": "configs/cvc.yaml",
    "brisc": "configs/brisc.yaml",
    "isic": "configs/isic.yaml",
    "isic2018": "configs/isic.yaml",
}


def _read_yaml(path):
    with open(path, "r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"YAML config must contain a mapping: {path}")
    return value


def _deep_merge(base, override):
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _resolve_config_path(config_arg, project_root):
    key = str(config_arg).lower().strip()
    candidate = SUPPORTED_CONFIGS.get(key, config_arg)
    path = Path(candidate)
    if not path.is_absolute():
        path = Path(project_root) / path
    if not path.is_file():
        presets = ", ".join(sorted(set(SUPPORTED_CONFIGS)))
        raise FileNotFoundError(f"Dataset config not found: {path}. Available presets: {presets}")
    return key, path


def _validate(common, dataset, common_path, dataset_path):
    required = ("training", "model", "architecture", "data", "test")
    missing = [name for name in required if name not in common]
    if missing:
        raise KeyError(f"Missing sections in {common_path}: {missing}")
    if str(common["model"].get("model_name", "")).lower() != "linkan":
        raise ValueError("The anonymous code package supports LINKAN only.")
    if str(common["training"].get("optimizer", {}).get("type", "")).lower() != "adamw":
        raise ValueError("Only the experiment AdamW optimizer configuration is supported.")
    if "data" not in dataset or "test" not in dataset:
        raise KeyError(f"Dataset config must contain data and test sections: {dataset_path}")
    forbidden = {"training", "model", "architecture"}.intersection(dataset)
    if forbidden:
        raise ValueError(f"Dataset config may not override shared experiment settings: {sorted(forbidden)}")


def load_config(config_arg, project_root):
    """Load shared experiment settings and one dataset overlay."""
    project_root = Path(project_root).resolve()
    config_key, dataset_path = _resolve_config_path(config_arg, project_root)
    common_path = project_root / "configs" / "common.yaml"
    common = _read_yaml(common_path)
    dataset = _read_yaml(dataset_path)
    _validate(common, dataset, common_path, dataset_path)

    training = copy.deepcopy(common["training"])
    model = copy.deepcopy(common["model"])
    architecture = copy.deepcopy(common["architecture"])
    data = _deep_merge(common["data"], dataset["data"])
    train = _deep_merge(training, model)
    train.update(data)
    train["architecture"] = architecture
    train["framework_config_version"] = int(common.get("framework_config_version", 1))

    test = _deep_merge(common["test"], dataset["test"])
    test.setdefault("resize", train["resize"])
    test.setdefault("crop", train.get("crop"))
    test.setdefault("normalize", copy.deepcopy(train.get("normalize", False)))
    test.setdefault("num_workers", train.get("num_workers", 0))

    for key in ("data_root", "train_manifest"):
        if key in train:
            train[key] = os.path.normpath(train[key])
    for key in ("test_image_dir", "test_label_dir", "test_manifest", "prediction_root"):
        if key in test:
            test[key] = os.path.normpath(test[key])

    return {
        "name": str(dataset.get("name") or config_key or dataset_path.stem),
        "train": train,
        "test": test,
        "source": {
            "framework_config_version": int(common.get("framework_config_version", 1)),
            "common": common,
            "dataset": dataset,
            "dataset_config": str(dataset_path.relative_to(project_root)),
        },
    }


__all__ = ["SUPPORTED_CONFIGS", "load_config"]

