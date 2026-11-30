"""Load shared experiment settings and dataset YAML overrides."""

import copy
from pathlib import Path

import yaml


MAIN_MODEL_NAME = "linkan"


SUPPORTED_CONFIGS = {
    "busi": "busi.yaml",
    "glas": "glas.yaml",
    "cvc": "cvc.yaml",
    "cvc-clinicdb": "cvc.yaml",
    "brisc": "brisc.yaml",
    "isic": "isic.yaml",
    "isic2018": "isic.yaml",
}


def _read_yaml(path):
    with path.open(encoding="utf-8-sig") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"YAML config must contain a mapping: {path}")
    return value


def _deep_merge(base, override):
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _spatial_size(value, name, optional=False):
    if value is None and optional:
        return None
    values = [value, value] if isinstance(value, int) else value
    if (not isinstance(values, (list, tuple)) or len(values) != 2
            or any(isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in values)):
        raise ValueError(f"{name} must be a positive integer or [height, width], got {value!r}")
    return list(values)


def _resolve_paths(settings, keys, project_root):
    for key in keys:
        value = settings.get(key)
        if value:
            path = Path(value).expanduser()
            settings[key] = str((project_root / path).resolve() if not path.is_absolute() else path)


def load_dataset_config(config_arg, project_root=None, model_name=None):
    """Merge configs/common.yaml and a preset or project-relative YAML path.

    Test spatial overrides remain explicit: absent overrides must not replace
    preprocessing recorded in a historical checkpoint's run configuration.
    """
    project_root = Path(project_root or Path(__file__).resolve().parent.parent).resolve()
    config_dir = project_root / "configs"
    key = str(config_arg).strip()
    preset = SUPPORTED_CONFIGS.get(key.lower())
    dataset_path = config_dir / preset if preset else Path(key).expanduser()
    if not dataset_path.is_absolute():
        dataset_path = project_root / dataset_path
    dataset_path = dataset_path.resolve()
    common_path = config_dir / "common.yaml"
    merged = _deep_merge(_read_yaml(common_path), _read_yaml(dataset_path))
    for section in ("training", "model", "architecture", "data", "test"):
        if not isinstance(merged.get(section), dict):
            raise ValueError(f"Missing or invalid {section} section: {dataset_path}")
    train = {}
    for section in ("training", "model", "data"):
        train.update(copy.deepcopy(merged[section]))
    train["dataset_name"] = str(merged.get("name") or dataset_path.stem)
    if model_name is not None:
        train["model_name"] = str(model_name)
    train["architecture"] = copy.deepcopy(merged["architecture"])
    train["framework_config_version"] = int(merged.get("framework_config_version", 1))
    train["resize"] = _spatial_size(train.get("resize"), "data.resize")
    train["crop"] = _spatial_size(train.get("crop"), "data.crop", optional=True)
    test = copy.deepcopy(merged["test"])
    if "resize" in test:
        test["resize"] = _spatial_size(test["resize"], "test.resize")
    if "crop" in test:
        test["crop"] = _spatial_size(test["crop"], "test.crop", optional=True)
    for field in ("batch_size", "epochs"):
        if int(train[field]) < 1:
            raise ValueError(f"training.{field} must be positive")
    if int(train["num_workers"]) < 0 or int(test.get("num_workers", 0)) < 0:
        raise ValueError("num_workers must be non-negative")
    if int(test.get("batch_size", 1)) < 1:
        raise ValueError("test.batch_size must be positive")
    if not 0 < float(train["validation"]["ratio"]) < 1:
        raise ValueError("training.validation.ratio must be between zero and one")
    _resolve_paths(train, ("data_root", "train_manifest"), project_root)
    _resolve_paths(test, ("test_image_dir", "test_label_dir", "test_manifest", "prediction_root"), project_root)
    for field in ("data_root", "image_ext", "label_ext", "in_channels", "out_channels", "model_name"):
        if not train.get(field):
            raise ValueError(f"Missing required setting: {field}")
    for field in ("test_image_dir", "test_label_dir"):
        if not test.get(field):
            raise ValueError(f"Missing required test setting: {field}")
    return {
        "name": str(merged.get("name") or dataset_path.stem),
        "train": train,
        "test": test,
        "effective": {"config": str(dataset_path), "common": str(common_path)},
    }


def get_legacy_spatial_config(dataset_name, model_name):
    """Use an explicit historical profile instead of guessing preprocessing."""
    full = load_dataset_config(dataset_name)
    dataset = _read_yaml(Path(full["effective"]["config"]))
    profile = (dataset.get("legacy_spatial") or {}).get(str(model_name))
    if not isinstance(profile, dict) or not {"resize", "crop", "normalize"} <= profile.keys():
        raise ValueError(
            f"No verified legacy_spatial profile for {dataset_name}/{model_name}. "
            "Use the checkpoint's run_config.json or explicitly configure its original "
            "resize, crop and normalize settings; keep --legacy-spatial off."
        )
    result = copy.deepcopy(profile)
    result["resize"] = _spatial_size(result["resize"], "legacy_spatial.resize")
    result["crop"] = _spatial_size(result["crop"], "legacy_spatial.crop", optional=True)
    return result


__all__ = ["SUPPORTED_CONFIGS", "load_dataset_config", "get_legacy_spatial_config"]
