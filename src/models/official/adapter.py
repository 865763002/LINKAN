import importlib.util
import os
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F


from src import PROJECT_ROOT


def _project_root():
    return PROJECT_ROOT


def _external_root(cfg=None):
    cfg = cfg or {}
    candidates = [
        cfg.get("external_models_root"),
        os.environ.get("LINKAN_EXTERNAL_MODELS_ROOT"),
        _project_root().parent / "GitHub",
    ]
    checked = []
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        checked.append(str(path))
        if path.exists():
            return path
    raise FileNotFoundError(
        "Official model root not found. Set LINKAN_EXTERNAL_MODELS_ROOT or "
        "add external_models_root to the config. Checked: " + ", ".join(checked)
    )


def _external_repo_root(cfg, repo_name):
    cfg = cfg or {}
    key = repo_name.strip("-").lower().replace("-", "_")
    aliases = [repo_name, key]
    candidates = [
        cfg.get(f"{key}_root"),
        _models_root(),
        cfg.get("external_models_root"),
        os.environ.get("LINKAN_EXTERNAL_MODELS_ROOT"),
        _project_root().parent / "GitHub",
    ]
    checked = []
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        checked.append(str(path))
        if path.name.lower() in {alias.lower() for alias in aliases} and path.exists():
            return path
        for alias in aliases:
            repo_path = path / alias
            checked.append(str(repo_path))
            if repo_path.exists():
                return repo_path
    raise FileNotFoundError(
        f"Official repo {repo_name} not found. Set LINKAN_EXTERNAL_MODELS_ROOT to the "
        "directory containing the official repos, or add external_models_root / "
        f"{key}_root to the config. Checked: " + ", ".join(checked)
    )


def _external_repo_root_prefer_official(cfg, repo_name):
    cfg = cfg or {}
    key = repo_name.strip("-").lower().replace("-", "_")
    aliases = [repo_name, key]
    candidates = [
        cfg.get(f"{key}_root"),
        cfg.get("external_models_root"),
        os.environ.get("LINKAN_EXTERNAL_MODELS_ROOT"),
        _project_root().parent / "GitHub",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path.name.lower() in {alias.lower() for alias in aliases} and path.exists():
            return path
        for alias in aliases:
            repo_path = path / alias
            if repo_path.exists():
                return repo_path
    key = repo_name.strip("-").lower().replace("-", "_")
    local_repo = _models_root() / key
    if local_repo.exists():
        return local_repo
    return _external_repo_root(cfg, repo_name)


def _models_root():
    return Path(__file__).resolve().parents[1]


def _positive_int(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        values = [_positive_int(item) for item in value]
        values = [item for item in values if item is not None]
        return min(values) if values else None
    try:
        value = int(value)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _square_model_size(cfg, default=224, *override_keys):
    for key in override_keys:
        size = _positive_int(cfg.get(key))
        if size is not None:
            return size
    for key in ("crop", "resize"):
        size = _positive_int(cfg.get(key))
        if size is not None:
            return size
    return int(default)


def _ensure_package(package_name, package_dir):
    parts = package_name.split(".")
    for index in range(1, len(parts)):
        parent_name = ".".join(parts[:index])
        child_name = ".".join(parts[:index + 1])
        parent = sys.modules.get(parent_name)
        if parent is None:
            parent = types.ModuleType(parent_name)
            parent.__path__ = []
            parent.__package__ = parent_name
            sys.modules[parent_name] = parent
        if child_name not in sys.modules:
            child = types.ModuleType(child_name)
            child.__path__ = []
            child.__package__ = child_name
            sys.modules[child_name] = child
            setattr(parent, parts[index], child)

    module = sys.modules.get(package_name)
    if module is not None:
        paths = list(getattr(module, "__path__", []))
        if str(package_dir) not in paths:
            paths.insert(0, str(package_dir))
            module.__path__ = paths
        return module

    module = types.ModuleType(package_name)
    module.__file__ = str(package_dir / "__init__.py")
    module.__path__ = [str(package_dir)]
    module.__package__ = package_name
    sys.modules[package_name] = module
    return module


def _load_module(module_name, file_path, package_dir=None):
    if package_dir is not None:
        _ensure_package(module_name.rsplit(".", 1)[0], package_dir)
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def _working_dir(path):
    old_cwd = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old_cwd)


class ConfigDict(dict):
    def __init__(self, value=None, **kwargs):
        super().__init__()
        value = value or {}
        self.update(value)
        self.update(kwargs)

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value

    def update(self, value=None, **kwargs):
        value = value or {}
        for key, item in dict(value, **kwargs).items():
            self[key] = self._wrap(item)

    @classmethod
    def _wrap(cls, value):
        if isinstance(value, dict) and not isinstance(value, ConfigDict):
            return ConfigDict(value)
        return value


def _install_ml_collections_fallback():
    if "ml_collections" in sys.modules:
        return
    try:
        __import__("ml_collections")
        return
    except ImportError:
        module = types.ModuleType("ml_collections")
        module.ConfigDict = ConfigDict
        sys.modules["ml_collections"] = module


class OutputAdapter(nn.Module):
    def __init__(self, model, returns_probability=False, model_size=None, binary_from_two_class=False):
        super().__init__()
        self.model = model
        self.returns_probability = returns_probability
        self.model_size = model_size
        self.binary_from_two_class = binary_from_two_class

    def forward(self, x):
        original_size = x.shape[-2:]
        if self.model_size is not None and original_size != (self.model_size, self.model_size):
            x = F.interpolate(x, size=(self.model_size, self.model_size), mode="bilinear", align_corners=False)
        out = self.model(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        if isinstance(out, dict):
            out = out.get("out", next(iter(out.values())))
        if self.binary_from_two_class:
            out = out[:, 1:2] - out[:, 0:1]
        if self.returns_probability:
            out = torch.logit(out.clamp(1e-6, 1 - 1e-6))
        if self.model_size is not None and out.shape[-2:] != original_size:
            out = F.interpolate(out, size=original_size, mode="bilinear", align_corners=False)
        return out


class ChannelAdapter(nn.Module):
    def __init__(self, model, in_channels, target_channels):
        super().__init__()
        self.model = model
        self.in_channels = in_channels
        self.target_channels = target_channels

    def forward(self, x):
        if x.shape[1] == self.target_channels:
            return self.model(x)
        if self.target_channels == 3 and x.shape[1] == 1:
            return self.model(x.repeat(1, 3, 1, 1))
        if self.target_channels == 1 and x.shape[1] == 3:
            return self.model(x.mean(dim=1, keepdim=True))
        raise ValueError(
            f"Cannot adapt {x.shape[1]} input channels to official model target "
            f"{self.target_channels} channels."
        )


class DictOutputAdapter(OutputAdapter):
    def __init__(self, model, key="out", **kwargs):
        super().__init__(model, **kwargs)
        self.key = key

    def forward(self, x):
        original_size = x.shape[-2:]
        if self.model_size is not None and original_size != (self.model_size, self.model_size):
            x = F.interpolate(x, size=(self.model_size, self.model_size), mode="bilinear", align_corners=False)
        out = self.model(x)
        if not isinstance(out, dict):
            raise TypeError(f"Expected official model to return dict, got {type(out).__name__}.")
        out = out[self.key]
        if self.returns_probability:
            out = torch.logit(out.clamp(1e-6, 1 - 1e-6))
        if out.shape[-2:] != original_size:
            out = F.interpolate(out, size=original_size, mode="bilinear", align_corners=False)
        return out


@contextmanager
def _temporary_sys_path(*paths):
    inserted = []
    for path in paths:
        path = str(path)
        if path and path not in sys.path:
            sys.path.insert(0, path)
            inserted.append(path)
    try:
        yield
    finally:
        for path in reversed(inserted):
            if path in sys.path:
                sys.path.remove(path)


def _load_python_prefix_module(module_name, file_path, stop_marker):
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    module = types.ModuleType(module_name)
    module.__file__ = str(file_path)
    module.__package__ = module_name.rsplit(".", 1)[0]
    source = Path(file_path).read_text(encoding="utf-8")
    if stop_marker in source:
        source = source.split(stop_marker, 1)[0]
    sys.modules[module_name] = module
    exec(compile(source, str(file_path), "exec"), module.__dict__)
    return module


def _load_patched_source_module(module_name, file_path, package_name=None, replacements=None):
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    module = types.ModuleType(module_name)
    module.__file__ = str(file_path)
    module.__package__ = package_name or module_name.rsplit(".", 1)[0]
    source = Path(file_path).read_text(encoding="utf-8")
    for old, new in (replacements or {}).items():
        source = source.replace(old, new)
    sys.modules[module_name] = module
    exec(compile(source, str(file_path), "exec"), module.__dict__)
    return module


class H2FormerInputAdapter(nn.Module):
    """Official H2Former uses four input channels; append luminance for RGB datasets."""

    def __init__(self, model, in_channels):
        super().__init__()
        self.model = model
        self.in_channels = in_channels

    def forward(self, x):
        if x.shape[1] == 4:
            adapted = x
        elif x.shape[1] == 3:
            adapted = torch.cat([x, x.mean(dim=1, keepdim=True)], dim=1)
        elif x.shape[1] == 1:
            adapted = x.repeat(1, 4, 1, 1)
        else:
            raise ValueError("Official H2Former adapter supports 1, 3, or 4 input channels.")
        return self.model(adapted)


def build_official_unet(in_channels, out_channels, cfg):
    root = _models_root() / "unet"
    if not root.exists() and (cfg.get("external_models_root") or os.environ.get("LINKAN_EXTERNAL_MODELS_ROOT")):
        root = _external_root(cfg) / "Pytorch-UNet" / "unet"
    module = _load_module("linkan_ext_pytorch_unet.unet_model", root / "unet_model.py", root)
    model = module.UNet(in_channels, out_channels, bilinear=bool(cfg.get("unet_bilinear", False)))
    return OutputAdapter(model)


def build_uctransnet(in_channels, out_channels, cfg):
    _install_ml_collections_fallback()
    root = _models_root() / "uctransnet"
    if not root.exists() and (cfg.get("external_models_root") or os.environ.get("LINKAN_EXTERNAL_MODELS_ROOT")):
        root = _external_root(cfg) / "UCTransNet"
        nets_dir = root / "nets"
    else:
        nets_dir = root
    config_module = _load_module("linkan_ext_uctransnet.Config", root / "Config.py")
    module = _load_module("linkan_ext_uctransnet.nets.UCTransNet", nets_dir / "UCTransNet.py", nets_dir)
    config = config_module.get_CTranS_config()
    config.n_classes = out_channels
    config.base_channel = int(cfg.get("uctransnet_base_channel", config.base_channel))
    model_size = _square_model_size(cfg, 224, "uctransnet_img_size")
    model = module.UCTransNet(
        config,
        n_channels=in_channels,
        n_classes=out_channels,
        img_size=model_size,
        vis=False,
    )
    return OutputAdapter(model, returns_probability=(out_channels == 1), model_size=model_size)


def build_transunet(in_channels, out_channels, cfg):
    _install_ml_collections_fallback()
    root = _models_root() / "transunet"
    if not root.exists() and (cfg.get("external_models_root") or os.environ.get("LINKAN_EXTERNAL_MODELS_ROOT")):
        root = _external_root(cfg) / "TransUNet" / "networks"
    module = _load_module("linkan_ext_transunet.networks.vit_seg_modeling", root / "vit_seg_modeling.py", root)
    config_name = str(cfg.get("transunet_config", "ViT-B_16"))
    config = module.CONFIGS[config_name]
    config.n_classes = out_channels
    config.n_skip = int(cfg.get("transunet_n_skip", getattr(config, "n_skip", 0)))
    if not hasattr(config, "skip_channels"):
        config.skip_channels = [0, 0, 0, 0]
    if in_channels != 3:
        raise ValueError("Official TransUNet adapter expects in_channels=3.")
    model = module.VisionTransformer(
        config,
        img_size=_square_model_size(cfg, 224, "transunet_img_size"),
        num_classes=out_channels,
        vis=False,
    )
    return OutputAdapter(model, model_size=_square_model_size(cfg, 224, "transunet_img_size"))


def _swin_config(cfg):
    img_size = _square_model_size(cfg, 224, "swin_img_size", "swin_unet_img_size")
    patch_size = int(cfg.get("swin_patch_size", 4))
    default_window = max(1, img_size // patch_size // 8)
    return SimpleNamespace(
        DATA=SimpleNamespace(IMG_SIZE=img_size),
        TRAIN=SimpleNamespace(USE_CHECKPOINT=bool(cfg.get("swin_use_checkpoint", False))),
        MODEL=SimpleNamespace(
            DROP_RATE=float(cfg.get("swin_drop_rate", 0.0)),
            DROP_PATH_RATE=float(cfg.get("swin_drop_path_rate", 0.2)),
            PRETRAIN_CKPT=cfg.get("swin_pretrain_ckpt"),
            SWIN=SimpleNamespace(
                PATCH_SIZE=int(cfg.get("swin_patch_size", 4)),
                IN_CHANS=int(cfg.get("in_channels", 3)),
                EMBED_DIM=int(cfg.get("swin_embed_dim", 96)),
                DEPTHS=list(cfg.get("swin_depths", [2, 2, 2, 2])),
                NUM_HEADS=list(cfg.get("swin_num_heads", [3, 6, 12, 24])),
                WINDOW_SIZE=int(cfg.get("swin_window_size", default_window)),
                MLP_RATIO=float(cfg.get("swin_mlp_ratio", 4.0)),
                QKV_BIAS=bool(cfg.get("swin_qkv_bias", True)),
                QK_SCALE=cfg.get("swin_qk_scale"),
                APE=bool(cfg.get("swin_ape", False)),
                PATCH_NORM=bool(cfg.get("swin_patch_norm", True)),
                FINAL_UPSAMPLE=str(cfg.get("swin_final_upsample", "expand_first")),
            ),
        ),
    )


def build_swin_unet(in_channels, out_channels, cfg):
    if in_channels != 3:
        raise ValueError("Official Swin-Unet adapter expects in_channels=3.")
    root = _models_root() / "swin_unet"
    if not root.exists() and (cfg.get("external_models_root") or os.environ.get("LINKAN_EXTERNAL_MODELS_ROOT")):
        root = _external_root(cfg) / "Swin-Unet" / "networks"
    module = _load_module("linkan_ext_swin_unet.networks.vision_transformer", root / "vision_transformer.py", root)
    config = _swin_config(cfg)
    model = module.SwinUnet(config, img_size=config.DATA.IMG_SIZE, num_classes=out_channels)
    return OutputAdapter(model, model_size=config.DATA.IMG_SIZE)


def build_vm_unet(in_channels, out_channels, cfg):
    # This bundled VM-UNet selects forward_corev0, which calls the Mamba API
    # (including z/return_last_state). A standalone selective_scan package is
    # not sufficient for that path. Test the real import, not just find_spec.
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    except (ImportError, OSError) as exc:
        raise ImportError(
            "VM-UNet requires a working "
            "mamba_ssm.ops.selective_scan_interface.selective_scan_fn import. "
            "Install Mamba compatible with this Python/PyTorch/CUDA environment. "
            "The chained exception contains the missing module or binary compatibility error."
        ) from exc
    if not callable(selective_scan_fn):
        raise ImportError("VM-UNet selective_scan_fn is not callable")
    root = _models_root() / "vmunet"
    if not root.exists() and (cfg.get("external_models_root") or os.environ.get("LINKAN_EXTERNAL_MODELS_ROOT")):
        root = _external_root(cfg) / "VM-UNet" / "models" / "vmunet"
    module = _load_module("linkan_ext_vm_unet.models.vmunet.vmunet", root / "vmunet.py", root)
    model = module.VMUNet(
        input_channels=in_channels,
        num_classes=out_channels,
        drop_path_rate=float(cfg.get("vmunet_drop_path_rate", 0.2)),
        load_ckpt_path=cfg.get("vmunet_ckpt_path"),
    )
    if cfg.get("vmunet_ckpt_path"):
        model.load_from()
    return OutputAdapter(model, returns_probability=(out_channels == 1))


def build_ecco_mamba(in_channels, out_channels, cfg):
    missing = [name for name in ("cupy", "mamba_ssm") if importlib.util.find_spec(name) is None]
    if missing:
        raise ImportError(
            "EccoMamba requires the official runtime dependencies: "
            + ", ".join(missing)
            + ". Install EccoMamba requirements before using --model-name eccomamba."
        )

    cfg = cfg or {}
    root = cfg.get("ecco_mamba_root") or cfg.get("eccomamba_root")
    local_root = _models_root() / "eccomamba"
    root = Path(root) if root else local_root if local_root.exists() else _external_repo_root(cfg, "EccoMamba")
    model_root = root / "models" / "EccoMamba"
    module = _load_module(
        "linkan_ext_eccomamba.models.EccoMamba.EccoMamba",
        model_root / "EccoMamba.py",
        model_root,
    )
    model_input_channels = 3 if in_channels == 1 else in_channels
    model = module.EccoMamba(
        input_channels=model_input_channels,
        num_classes=out_channels,
        depths=list(cfg.get("eccomamba_depths", [2, 2, 9, 2])),
        depths_decoder=list(cfg.get("eccomamba_depths_decoder", [2, 9, 2, 2])),
        drop_path_rate=float(cfg.get("eccomamba_drop_path_rate", 0.2)),
        load_ckpt_path=cfg.get("eccomamba_ckpt_path"),
    )
    if cfg.get("eccomamba_ckpt_path"):
        model.load_from()
    return OutputAdapter(model, returns_probability=(out_channels == 1))


def build_repsegnet(in_channels, out_channels, cfg):
    if in_channels != 3:
        raise ValueError("RepSegNet adapter expects in_channels=3.")

    cfg = cfg or {}
    root = cfg.get("repsegnet_root") or cfg.get("rep_segnet_root")

    def build_local_repsegnet():
        from src.models.repsegnet import Rep_UNET_down

        num_classes = 2 if out_channels == 1 else out_channels
        model = Rep_UNET_down(
            num_classes=num_classes,
            in_channels=in_channels,
            base_channels=int(cfg.get("repsegnet_base_channels", 32)),
        )
        return OutputAdapter(model, binary_from_two_class=(out_channels == 1))

    if not root:
        return build_local_repsegnet()

    try:
        root = Path(root) if root else _external_repo_root(cfg, "RepSegNet")
    except FileNotFoundError:
        if root:
            raise
        return build_local_repsegnet()

    model_file = root / "geoseg" / "models" / "MixerUnetcopy.py"
    if not model_file.exists():
        if not cfg.get("repsegnet_root") and not cfg.get("rep_segnet_root"):
            return build_local_repsegnet()
        raise FileNotFoundError(f"RepSegNet model file not found: {model_file}")

    with _temporary_sys_path(root):
        module = _load_patched_source_module(
            "linkan_ext_repsegnet.MixerUnetcopy",
            model_file,
            package_name="linkan_ext_repsegnet",
            replacements={"from torchsummary import summary": "summary = None"},
        )
    num_classes = 2 if out_channels == 1 else out_channels
    model = module.Rep_UNET_down(num_classes=num_classes)
    return OutputAdapter(model, binary_from_two_class=(out_channels == 1))


def build_lkca_net(in_channels, out_channels, cfg):
    if in_channels != 3:
        raise ValueError("LKCA-Net adapter expects in_channels=3.")

    cfg = cfg or {}
    root = cfg.get("lkca_net_root") or cfg.get("lkcanet_root")
    root = Path(root) if root else _models_root() / "lkcanet"
    if not root.exists():
        raise FileNotFoundError(f"LKCA-Net source not found: {root}")
    model_size = int(cfg.get("lkca_img_size", cfg.get("lkcanet_img_size", 256)))
    if model_size not in (224, 256):
        raise ValueError("LKCA-Net supports lkca_img_size 224 or 256.")

    _ensure_package("backbone", root / "backbone")
    _ensure_package("networks", root / "networks")
    maxxvit_module = _load_patched_source_module(
        "backbone.maxxvit",
        root / "backbone" / "maxxvit.py",
        package_name="backbone",
        replacements={
            "from dataclasses import dataclass, replace": "from dataclasses import dataclass, field, replace",
            "conv_cfg: MaxxVitConvCfg = MaxxVitConvCfg()": (
                "conv_cfg: MaxxVitConvCfg = field(default_factory=MaxxVitConvCfg)"
            ),
            "transformer_cfg: MaxxVitTransformerCfg = MaxxVitTransformerCfg()": (
                "transformer_cfg: MaxxVitTransformerCfg = field(default_factory=MaxxVitTransformerCfg)"
            ),
        },
    )
    setattr(sys.modules["backbone"], "maxxvit", maxxvit_module)
    network_module = _load_patched_source_module(
        "backbone.network",
        root / "backbone" / "network.py",
        package_name="backbone",
        replacements={
            "elif (img_size == 256):\n            self.backbone = maxxvit_rmlp_small_rw_256_4out()\n            print('Loading:', './pretrained_pth/maxvit/maxxvit_rmlp_small_rw_256_sw-37e217ff.pth')\n            state_dict = torch.load('./backbone/pretrained_pth/maxvit/maxxvit_rmlp_small_rw_256_sw-37e217ff.pth')": (
                "elif (img_size == 256):\n            self.backbone = maxxvit_rmlp_small_rw_256_4out()\n            if pretrain:\n                print('Loading:', './pretrained_pth/maxvit/maxxvit_rmlp_small_rw_256_sw-37e217ff.pth')\n                state_dict = torch.load('./backbone/pretrained_pth/maxvit/maxxvit_rmlp_small_rw_256_sw-37e217ff.pth')"
            ),
        },
    )
    setattr(sys.modules["backbone"], "network", network_module)
    deform_module = _load_patched_source_module(
        "networks.deform_ops",
        root / "networks" / "deform_ops.py",
        package_name="networks",
        replacements={
            "kernel_size=self.kernel_size,\n                                         stride=self.stride,\n                                         padding=self.padding)": (
                "kernel_size=self.kernel_size,\n                                         stride=self.stride,\n                                         padding=self.padding,\n                                         dilation=self.dilation)"
            ),
        },
    )
    setattr(sys.modules["networks"], "deform_ops", deform_module)
    with _temporary_sys_path(root):
        module = _load_patched_source_module(
            "networks.net",
            root / "networks" / "net.py",
            package_name="networks",
            replacements={
                "self.encoder = MaxViT4Out_Small(n_class=num_classes, img_size=img_size)": (
                    "self.encoder = MaxViT4Out_Small(n_class=num_classes, img_size=img_size, pretrain=False)"
                ),
            },
        )

    model = module.NET(
        img_size=model_size,
        num_classes=out_channels,
        clusters=list(cfg.get("lkca_clusters", [2, 2, 2, 2])),
        dims=list(cfg.get("lkca_dims", [96, 192, 384, 768])),
        depths=list(cfg.get("lkca_depths", [1, 2, 4, 2])),
        expansion=list(cfg.get("lkca_expansion", [4, 4, 4, 4])),
        heads=list(cfg.get("lkca_heads", [4, 4, 8, 8])),
        kernel0=list(cfg.get("lkca_kernel0", [5, 5, 5, 5])),
        kernel1=list(cfg.get("lkca_kernel1", [7, 7, 7, 7])),
        dilation=list(cfg.get("lkca_dilation", [3, 3, 3, 3])),
        deep_supervision=True,
    )
    return OutputAdapter(model, model_size=model_size)


def build_h2former(in_channels, out_channels, cfg):
    root = _models_root() / "h2former"
    module = _load_module("_linkan_official_h2former.H2Former", root / "H2Former.py", root)
    model_size = _square_model_size(cfg, 224, "h2former_img_size")
    model = module.res34_swin_MS(model_size, out_channels)
    return OutputAdapter(H2FormerInputAdapter(model, in_channels), model_size=model_size)


def build_missformer(in_channels, out_channels, cfg):
    if in_channels not in (1, 3):
        raise ValueError("Official MISSFormer adapter expects in_channels=1 or 3.")
    root = _models_root() / "missformer"
    module = _load_module("linkan_ext_missformer.MISSFormer", root / "MISSFormer.py", root)
    model = module.MISSFormer(
        num_classes=out_channels,
        token_mlp_mode=str(cfg.get("missformer_token_mlp_mode", "mix_skip")),
        encoder_pretrained=bool(cfg.get("missformer_encoder_pretrained", False)),
    )
    return OutputAdapter(model, model_size=224)


def build_condseg(in_channels, out_channels, cfg):
    if in_channels != 3:
        raise ValueError("Official ConDSeg adapter expects in_channels=3.")
    if out_channels != 1:
        raise ValueError("Official ConDSeg adapter currently supports binary segmentation only.")
    root = _external_repo_root(cfg, "ConDSeg")
    model_size = _square_model_size(cfg, 256, "condseg_img_size")
    variant = str(cfg.get("condseg_variant", "resnet")).lower()
    with _temporary_sys_path(root), _working_dir(root):
        if variant in {"pvt", "pvtv2"}:
            module = _load_module(
                "linkan_ext_condseg.network_pvt.model",
                root / "network_pvt" / "model.py",
                root / "network_pvt",
            )
            model = module.ConDSeg_pvt(H=model_size, W=model_size)
        else:
            module = _load_module(
                "linkan_ext_condseg.network.model",
                root / "network" / "model.py",
                root / "network",
            )
            original_resnet50 = module.resnet50
            module.resnet50 = (
                lambda pretrained=False, progress=True, **kwargs: original_resnet50(
                    pretrained=bool(cfg.get("condseg_pretrained", False)),
                    progress=progress,
                    **kwargs,
                )
            )
            model = module.ConDSeg(H=model_size, W=model_size)
    return OutputAdapter(model, returns_probability=True, model_size=model_size)


def build_nnwnet(in_channels, out_channels, cfg):
    root = _external_repo_root(cfg, "nnWNet")
    module = _load_python_prefix_module(
        "linkan_ext_nnwnet.nnUNetTrainer_WNet2D",
        root / "nnUNetTrainer_WNet2D.py",
        "from torch._dynamo import OptimizedModule",
    )
    model = module.WNet2D(
        in_channel=in_channels,
        num_classes=out_channels,
        deep_supervised=bool(cfg.get("nnwnet_deep_supervision", False)),
        layer_channel=list(cfg.get("nnwnet_layer_channel", [16, 32, 64, 128, 256])),
        global_dim=list(cfg.get("nnwnet_global_dim", [8, 16, 32, 64, 128])),
        num_heads=list(cfg.get("nnwnet_num_heads", [1, 2, 4, 8])),
        sr_ratio=list(cfg.get("nnwnet_sr_ratio", [8, 4, 2, 1])),
    )
    return OutputAdapter(model)


def build_zig_rir(in_channels, out_channels, cfg):
    root = _external_repo_root_prefer_official(cfg, "Zig-RiR")
    model_size = _square_model_size(cfg, 224, "zig_rir_img_size")
    channels = list(cfg.get("zig_rir_channels", [96, 192, 384, 768]))
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(_project_root() / ".torch_extensions_zigrir"))
    with _temporary_sys_path(root), _working_dir(root):
        try:
            module = _load_module("linkan_ext_zig_rir.Zig_RiR2d", root / "Zig_RiR2d.py")
        except Exception as exc:
            raise RuntimeError(
                "Zig-RiR 2D requires compiling its CUDA WKV extension. Install the Windows "
                "C++ build tools so `cl` is available, keep `ninja` installed, and run on a "
                "CUDA-capable environment."
            ) from exc
        if hasattr(module, "Decoder"):
            def decoder_forward(self, x1, x2):
                x1 = self.up(x1)
                if x1.shape[-2:] != x2.shape[-2:]:
                    x1 = F.interpolate(x1, size=x2.shape[-2:], mode="bilinear", align_corners=False)
                x = torch.cat((x1, x2), dim=1)
                x = self.conv_bn_relu(x)
                return x

            module.Decoder.forward = decoder_forward
        model = module.ZRiR(channels=channels, num_classes=out_channels, img_size=model_size, in_chans=in_channels)
    return OutputAdapter(model, model_size=model_size)


def build_cenet(in_channels, out_channels, cfg):
    root = _external_repo_root(cfg, "cenet")
    src = root / "src"
    module = _load_module(
        "linkan_ext_cenet.networks.cenet.net",
        src / "networks" / "cenet" / "net.py",
        src / "networks" / "cenet",
    )
    model_size = int(cfg.get("cenet_img_size", 224))
    model = module.CENet(
        input_channels=in_channels,
        num_classes=out_channels,
        scale_factors=list(cfg.get("cenet_scale_factors", [0.8, 0.4])),
        diffatt_num_heads=list(cfg.get("cenet_diffatt_num_heads", [2, 2, 2])),
        encoder=str(cfg.get("cenet_encoder", "pvt_v2_b2")),
        enc_pretrain=bool(cfg.get("cenet_enc_pretrain", False)),
        freeze_bb=bool(cfg.get("cenet_freeze_bb", False)),
        skip_mode=str(cfg.get("cenet_skip_mode", "cat")),
        dec_up_block=str(cfg.get("cenet_dec_up_block", "eucb")),
        out_merge_mode=str(cfg.get("cenet_out_merge_mode", "cat")),
        out_up_block=str(cfg.get("cenet_out_up_block", "eucb")),
        out_up_ks=int(cfg.get("cenet_out_up_ks", 3)),
        base_ptdir=str(root / "pretrained_pth"),
    )
    return OutputAdapter(model, model_size=model_size)


def build_gms(in_channels, out_channels, cfg):
    root = _external_repo_root(cfg, "GMS")
    module = _load_module(
        "linkan_ext_gms.networks.latent_mapping_model",
        root / "networks" / "latent_mapping_model.py",
        root / "networks",
    )
    if bool(cfg.get("gms_use_latent_vae", False)):
        raise NotImplementedError(
            "GMS official training is a latent VAE pipeline and is not equivalent to this "
            "image-to-mask framework. Use the official GMS train.py with VAE weights, or set "
            "gms_use_latent_vae=false to run only its ResAttnUNet mapping backbone as an ablation."
        )
    gms_kwargs = {
        "in_channel": in_channels,
        "out_channels": out_channels,
        "num_res_blocks": int(cfg.get("gms_num_res_blocks", 2)),
        "ch": int(cfg.get("gms_ch", 32)),
        "ch_mult": tuple(cfg.get("gms_ch_mult", [1, 2, 4, 4])),
    }
    max_attention_tokens = int(cfg.get("gms_max_attention_tokens", 4096))
    try:
        model = module.ResAttnUNet(**gms_kwargs, max_attention_tokens=max_attention_tokens)
    except TypeError:
        model = module.ResAttnUNet(**gms_kwargs)
        for submodule in model.modules():
            if hasattr(submodule, "max_attention_tokens"):
                submodule.max_attention_tokens = max_attention_tokens
    return OutputAdapter(model)


OFFICIAL_BUILDERS = {
    "unet": build_official_unet,
    "uctransnet": build_uctransnet,
    "transunet": build_transunet,
    "swin_unet": build_swin_unet,
    "vmunet": build_vm_unet,
    "vm_unet": build_vm_unet,
    "eccomamba": build_ecco_mamba,
    "ecco_mamba": build_ecco_mamba,
    "repsegnet": build_repsegnet,
    "rep_segnet": build_repsegnet,
    "rep_unet": build_repsegnet,
    "lkcanet": build_lkca_net,
    "lkca_net": build_lkca_net,
    "lkca": build_lkca_net,
    "h2former": build_h2former,
    "missformer": build_missformer,
    "condseg": build_condseg,
    "nnwnet": build_nnwnet,
    "nn_w_net": build_nnwnet,
    "zig_rir": build_zig_rir,
    "zigrir": build_zig_rir,
    "cenet": build_cenet,
    "gms": build_gms,
}
