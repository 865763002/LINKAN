from .linkan import LINKAN
from .losses import UnifiedSegmentationLoss, build_loss


def build_model(cfg):
    """Build the single anonymous-submission architecture."""
    kik = (cfg.get("architecture") or {}).get("kik") or {}
    return LINKAN(
        input_channels=int(cfg["in_channels"]),
        num_classes=int(cfg["out_channels"]),
        stage_channels=cfg.get("stage_channels", [64, 128, 256, 384, 512]),
        norm_type=str(cfg.get("norm_type", "group")),
        kik_positions=kik.get("positions", "deep3"),
        kik_use_inner=bool(kik.get("use_inner", True)),
        kik_use_outer=bool(kik.get("use_outer", True)),
        kik_feedback_mode=kik.get("feedback_mode", "residual"),
        kik_window_sizes=kik.get("window_sizes"),
        kik_local_scale_init=float(kik.get("local_scale_init", 0.1)),
        kik_beta_init=float(kik.get("beta_init", 0.1)),
        kan_drop_rate=float(cfg.get("kan_drop_rate", 0.0)),
        kan_drop_path_rate=float(cfg.get("kan_drop_path_rate", 0.0)),
        kan_grid_size=int(cfg.get("kan_grid_size", 5)),
        kan_grid_update_interval=int(cfg.get("kan_grid_update_interval", 0)),
        kan_grid_update_max_samples=int(cfg.get("kan_grid_update_max_samples", 1024)),
        kan_fast_init=bool(cfg.get("linkan_fast_kan_init", True)),
        pbsf_use_recalibration=bool(cfg.get("linkan_pbsf_use_recalibration", True)),
        pbsf_pred_temperature=float(cfg.get("linkan_pbsf_pred_temperature", 2.0)),
        pbsf_fusion_scale_init=float(cfg.get("linkan_pbsf_fusion_scale_init", 0.1)),
        mgpg_inplane=int(cfg.get("mgpg_inplane", 80)),
        mgpg_reduce_channels=int(cfg.get("mgpg_reduce_channels", 24)),
        mgpg_output_channels=int(cfg.get("mgpg_output_channels", 48)),
        head_bias_init=float(cfg.get("linkan_head_bias_init", -1.5)),
    )


__all__ = ["LINKAN", "UnifiedSegmentationLoss", "build_loss", "build_model"]

