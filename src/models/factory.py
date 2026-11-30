from configs import MAIN_MODEL_NAME
from src.models.linkan import LINKAN

from .common import UnifiedOutputAdapter


LINKAN_MODEL_NAMES = {MAIN_MODEL_NAME}
LEGACY_GUIDED_MODEL_NAME = "linkan_kik_mgpg"


def _checkpoint_linkan_source_hash(cfg):
    metadata = cfg.get("_run_metadata") or {}
    version = metadata.get("model_version") or {}
    files = version.get("files") or {}
    return str(files.get("src/models/linkan.py") or files.get("linkan.py", "")).lower()


def _official_builders():
    try:
        from .official import OFFICIAL_BUILDERS
    except ModuleNotFoundError:
        return {}
    return OFFICIAL_BUILDERS


LOCAL_BUILDER_NAMES = {
    "nnunet",
    "attunet",
    "unet_plus_plus",
    "unext",
    "rolling_unet",
    "umamba",
    "ukan",
    "kmunet",
    "segmamba",
    "medvkan",
    "medclipseg",
    "cswinunetr",
    "pmrnet",
    "kanainet",
    "asymnet",
}


def _local_builder(name):
    if name == "cswinunetr":
        from .cswinunetr import CSWinUNETR

        return CSWinUNETR
    if name == "pmrnet":
        from .pmrnet import PMRNet

        return PMRNet
    if name == "asymnet":
        from .asymnet import ASyMnet

        return ASyMnet
    if name == "medvkan":
        from .medvkan import MedVKAN

        return MedVKAN
    if name == "segmamba":
        from .segmamba import SegMamba

        return SegMamba
    if name == "kmunet":
        from .kmunet import KMUNet

        return KMUNet
    if name == "nnunet":
        from .nnunet import NNUNet

        return NNUNet
    if name == "attunet":
        from .attunet import AttUNet

        return AttUNet
    if name == "unet_plus_plus":
        from .unet_plus_plus import UNetPlusPlus

        return UNetPlusPlus
    if name == "unext":
        from .unext import UNext

        return UNext
    if name == "rolling_unet":
        from .rolling_unet import RollingUNet

        return RollingUNet
    if name == "umamba":
        from .umamba import UMamba

        return UMamba
    if name == "ukan":
        from .ukan import UKAN

        return UKAN
    return None


def _canonical_name(name):
    name = str(name).strip().lower().replace("-", "_")
    if name in {"cswinunetr", "cswin_unetr"}:
        return "cswinunetr"
    if name in {"pmrnet", "pmr_net"}:
        return "pmrnet"
    if name in {"kanainet", "kan_ainet", "kan_ai_net"}:
        return "kanainet"
    if name in {"asymnet", "asym_net"}:
        return "asymnet"
    if name in {"medclipseg", "med_clip_seg", "med_clipseg"}:
        return "medclipseg"
    if name in {"linkan", "lin_kan"}:
        return "linkan"
    if name in {"kmunet", "km_unet", "km_u_net"}:
        return "kmunet"
    if name in {"medvkan", "med_vkan"}:
        return "medvkan"
    if name in {"segmamba", "seg_mamba", "segmamba2d", "segmamba_2d"}:
        return "segmamba"
    if name.startswith("nnunet") or name.startswith("nn_unet") or name.startswith("nnu_net"):
        return "nnunet"
    if name.startswith("attunet") or name.startswith("att_unet") or name.startswith("attention_unet"):
        return "attunet"
    if (
        name.startswith("unet_plus_plus")
        or name.startswith("unetplusplus")
        or name.startswith("unet++")
        or name.startswith("u_net++")
        or name.startswith("u_net_plus_plus")
    ):
        return "unet_plus_plus"
    if name.startswith("unext") or name.startswith("u_next"):
        return "unext"
    if name.startswith("rolling_unet"):
        return "rolling_unet"
    if name.startswith("umamba") or name.startswith("u_mamba"):
        return "umamba"
    if name == "ukan" or name.startswith("u_kan"):
        return "ukan"
    if name.startswith("swinunet") or name.startswith("swin_unet"):
        return "swin_unet"
    if name.startswith("vmunet") or name.startswith("vm_unet"):
        return "vmunet"
    if name.startswith("eccomamba") or name.startswith("ecco_mamba") or name.startswith("ecco_mamba_unet"):
        return "eccomamba"
    if name.startswith("repsegnet") or name.startswith("rep_segnet") or name.startswith("rep_unet"):
        return "repsegnet"
    if name.startswith("lkcanet") or name.startswith("lkca_net") or name == "lkca":
        return "lkcanet"
    if name.startswith("h2former") or name.startswith("h2_former"):
        return "h2former"
    if name.startswith("missformer") or name.startswith("miss_former"):
        return "missformer"
    if name.startswith("condseg") or name.startswith("con_dseg") or name.startswith("con_d_seg"):
        return "condseg"
    if name.startswith("nnwnet") or name.startswith("nn_wnet") or name.startswith("nn_w_net"):
        return "nnwnet"
    if name.startswith("zig_rir") or name.startswith("zigrir") or name.startswith("zig_rir2d"):
        return "zig_rir"
    if name.startswith("cenet") or name.startswith("ce_net"):
        return "cenet"
    if name == "gms" or name.startswith("gms_"):
        return "gms"
    if name.startswith("uctransnet") or name.startswith("uc_transnet"):
        return "uctransnet"
    if name.startswith("transunet") or name.startswith("trans_unet"):
        return "transunet"
    if name in {"unet", "u_net"}:
        return "unet"
    return name


def is_linkan_model(name):
    return _canonical_name(name) in {MAIN_MODEL_NAME, LEGACY_GUIDED_MODEL_NAME}


def build_model(cfg):
    name = _canonical_name(cfg.get("model_arch") or cfg.get("arch") or cfg["model_name"])
    in_channels = int(cfg["in_channels"])
    out_channels = int(cfg["out_channels"])
    architecture = cfg.get("architecture") or {}
    if name == "kanainet":
        from .kanainet import KANAINet

        return UnifiedOutputAdapter(KANAINet(cfg))
    if name == "medclipseg":
        from .medclipseg import MedCLIPSeg

        return UnifiedOutputAdapter(MedCLIPSeg(cfg))
    if name == LEGACY_GUIDED_MODEL_NAME:
        raise ValueError(f"Use {MAIN_MODEL_NAME} for KIK-guided MGPG. "
                         "Pass historical checkpoint files to main.py --mode test --checkpoint.")
    if name in LINKAN_MODEL_NAMES:
        kik_cfg = architecture.get("kik") or {}
        decoder_cfg = architecture.get("decoder") or {}
        unknown_decoder_keys = set(decoder_cfg) - {"type"}
        if unknown_decoder_keys:
            raise ValueError(f"Unsupported decoder settings: {sorted(unknown_decoder_keys)}")
        encoder_type = str(cfg.get("linkan_encoder_type", "legacy")).lower()
        if encoder_type != "legacy":
            raise ValueError("Only the restored legacy LINKAN encoder is supported; nested checkpoints require their original implementation.")
        nested_keys = {"depths", "inner_dims", "word_size", "base_image_size",
                       "inner_policy", "mlp_ratio", "layer_scale_init"}
        if nested_keys.intersection(kik_cfg):
            raise ValueError(f"Nested KIK settings are incompatible with the legacy encoder: {sorted(nested_keys.intersection(kik_cfg))}")
        legacy_hash_match = (
            _checkpoint_linkan_source_hash(cfg)
            == "2d1a9adac9806195762d5c1f6a3c08adfca0b76278d39403f29000c6194e52f4"
        )
        stage_channels = cfg.get("stage_channels")
        if legacy_hash_match or (stage_channels is None and "linkan_ukan_embed_dims" in cfg):
            embed_dims = tuple(
                int(value)
                for value in cfg.get(
                    "linkan_ukan_embed_dims", (224, 320, 448)
                )
            )
            if len(embed_dims) != 3:
                raise ValueError(
                    "LINKAN requires three linkan_ukan_embed_dims."
                )
            stage_channels = [
                embed_dims[0] // 8,
                embed_dims[0] // 4,
                *embed_dims,
            ]
        model = LINKAN(
            input_channels=in_channels,
            num_classes=out_channels,
            stage_channels=stage_channels,
            encoder_type=encoder_type,
            decoder_type=decoder_cfg.get("type", "legacy"),
            norm_type=str(cfg.get("norm_type", "group")),
            ukan_drop_rate=float(cfg.get("ukan_drop_rate", 0.0)),
            ukan_drop_path_rate=float(cfg.get("ukan_drop_path_rate", 0.0)),
            ukan_grid_size=int(cfg.get("ukan_grid_size", 5)),
            ukan_grid_update_interval=int(cfg.get("ukan_grid_update_interval", 0)),
            ukan_grid_update_max_samples=int(cfg.get("ukan_grid_update_max_samples", 1024)),
            use_kik=bool(cfg.get("linkan_use_kik", True)),
            kik_block_type=cfg.get(
                "linkan_kik_block_type",
                "kik" if bool(cfg.get("linkan_use_kik", True)) else "none",
            ),
            kik_positions=kik_cfg.get("positions", cfg.get("linkan_kik_positions", "deep3")),
            kik_use_inner=bool(kik_cfg.get("use_inner", cfg.get("linkan_kik_use_inner", True))),
            kik_use_outer=bool(kik_cfg.get("use_outer", cfg.get("linkan_kik_use_outer", True))),
            kik_feedback_mode=kik_cfg.get("feedback_mode", "residual"),
            kik_window_sizes=kik_cfg.get("window_sizes"),
            kik_local_scale_init=float(
                kik_cfg.get("local_scale_init", kik_cfg.get("alpha_init", 0.1))
            ),
            kik_beta_init=float(kik_cfg.get("beta_init", 0.1)),
            ukan_fast_init=bool(cfg.get("linkan_fast_kan_init", cfg.get("ukan_fast_init", True))),
            use_kan=bool(cfg.get("linkan_use_kan", True)),
            ukan_mixer_type=cfg.get("linkan_ukan_mixer_type"),
            use_ubsf=bool(cfg.get("linkan_use_ubsf", True)),
            use_mgpg=bool(cfg.get("linkan_use_mgpg", True)),
            skip_fusion_type=(
                cfg.get("linkan_skip_fusion_type", "pbsf")
                if bool(cfg.get("linkan_use_ubsf", True))
                else "projection"
            ),
            gradient_prior_type=(
                cfg.get("linkan_gradient_prior_type", "mgpg")
                if bool(cfg.get("linkan_use_mgpg", True))
                else "none"
            ),
            use_edge_aux=bool(cfg.get("use_edge_aux", True)),
            mgpg_inplane=int(cfg.get("mgpg_inplane", cfg.get("linkan_mgpg_inplane", 80))),
            mgpg_reduce_channels=int(cfg.get("mgpg_reduce_channels", cfg.get("linkan_mgpg_reduce_channels", 24))),
            mgpg_output_channels=int(cfg.get("mgpg_output_channels", cfg.get("linkan_mgpg_output_channels", 48))),
            head_bias_init=float(cfg.get("linkan_head_bias_init", -1.5)),
            kik_inner_projection=kik_cfg.get("inner_projection"),
            kik_outer_projection=kik_cfg.get("outer_projection", "kan"),
            ukan_spline_order=int(cfg.get("ukan_spline_order", 3)),
            pbsf_options={
                **(cfg.get("linkan_pbsf_options") or {}),
                **(architecture.get("pbsf") or {}),
            },
            detach_coarse_features=bool(cfg.get("linkan_detach_coarse_features", True)),
            mgpg_operator_mode=cfg.get("linkan_mgpg_operator_mode", "full"),
            guidance_options=architecture.get("mgpg_guidance"),
        )
        return UnifiedOutputAdapter(model)
    local_builder = _local_builder(name)
    if local_builder is not None:
        return UnifiedOutputAdapter(local_builder(in_channels, out_channels))
    official_builders = _official_builders()
    if name in official_builders:
        return UnifiedOutputAdapter(official_builders[name](in_channels, out_channels, cfg))
    available = ", ".join(sorted(LOCAL_BUILDER_NAMES | set(official_builders) | LINKAN_MODEL_NAMES))
    raise ValueError(f"Unsupported model_name/model_arch: {cfg.get('model_name')}. Available: {available}")
