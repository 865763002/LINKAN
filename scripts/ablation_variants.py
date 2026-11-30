"""Shared, explicit LINKAN ablations for CVC-ClinicDB and GlaS."""

import copy

from configs import MAIN_MODEL_NAME


# Paths address the flattened training configuration, not separate YAML files.
VARIANTS = {
    "full": ("完整 LINKAN / Deep-3 / 残差反馈", {}),
    "baseline": ("移除 KIK、MGPG、PBSF", {
        "linkan_use_kik": False, "linkan_use_mgpg": False, "linkan_use_ubsf": False}),
    "only_kik": ("仅 KIK", {"linkan_use_mgpg": False, "linkan_use_ubsf": False}),
    "no_kik": ("移除 KIK", {"linkan_use_kik": False}),
    "no_mgpg": ("移除 MGPG", {"linkan_use_mgpg": False}),
    "no_pbsf": ("移除 PBSF", {"linkan_use_ubsf": False}),
    "pbsf_to_attention": ("PBSF → Attention Gate", {"linkan_skip_fusion_type": "attention_gate"}),
    "mgpg_to_sobel": ("MGPG → 固定 Sobel", {
        "linkan_gradient_prior_type": "sobel", "loss.weights.edge": 0.0}),
    "kik_to_kan": ("KIK → 单层级 KAN", {"linkan_kik_block_type": "kan"}),
    "deep2": ("Deep-2：enc3、enc4", {"architecture.kik.positions": ["enc3", "enc4"]}),
    "deep4": ("Deep-4：enc1 至 enc4", {"architecture.kik.positions": "all4"}),
    "inner_only": ("仅 Inner KAN", {"architecture.kik.use_outer": False}),
    "outer_only": ("仅 Outer KAN", {"architecture.kik.use_inner": False}),
    "fusion_feedback": ("融合反馈", {"architecture.kik.feedback_mode": "fusion"}),
    "inner_mlp": ("Inner → 参数近似匹配 MLP", {"architecture.kik.inner_projection": "matched_mlp"}),
    "outer_mlp": ("Outer → 参数近似匹配 MLP", {"architecture.kik.outer_projection": "matched_mlp"}),
    "all_mlp": ("Inner、Outer → 参数近似匹配 MLP", {
        "architecture.kik.inner_projection": "matched_mlp",
        "architecture.kik.outer_projection": "matched_mlp"}),
    "no_edge_loss": ("移除边界辅助损失", {"loss.weights.edge": 0.0}),
    "no_mgpg_guidance": ("移除 KIK 对 MGPG 的语义引导", {
        "architecture.mgpg_guidance.enabled": False}),
    "pbsf_semantic_only": ("PBSF 仅语义门控", {"architecture.pbsf.gated.protection_mode": "none"}),
    "mgpg_plain": ("MGPG 梯度卷积 → 普通卷积", {"linkan_mgpg_operator_mode": "plain"}),
    "mgpg_directional": ("MGPG 仅方向梯度算子", {"linkan_mgpg_operator_mode": "directional"}),
    "mgpg_circular": ("MGPG 仅圆形梯度算子", {"linkan_mgpg_operator_mode": "circular"}),
}

PAPER_VARIANTS = tuple(VARIANTS)[:14]
REVIEW_VARIANTS = ("full", "inner_mlp", "outer_mlp", "all_mlp", "no_edge_loss", "no_mgpg_guidance", "pbsf_semantic_only")
OPERATOR_VARIANTS = ("full", "mgpg_plain", "mgpg_directional", "mgpg_circular")
SUITES = {
    "paper": PAPER_VARIANTS,
    "review": REVIEW_VARIANTS,
    "revision": (*PAPER_VARIANTS, *REVIEW_VARIANTS[1:]),
    "operators": OPERATOR_VARIANTS,
    "all": tuple(VARIANTS),
}

# Each point changes only the named factor relative to the shared full run.
SENSITIVITY_SWEEPS = {
    "KIK window size": ((4, "kik_window_4"), (8, "full"), (16, "kik_window_16")),
    # The x coordinate is the BCE weight; Dice is its complement.
    "BCE/Dice ratio": ((0.25, "bce_dice_0p25_0p75"), (0.5, "full"),
                       (0.75, "bce_dice_0p75_0p25")),
    "Auxiliary loss weight": ((0, "aux_weight_0"), (0.025, "aux_weight_0p025"),
                              (0.05, "full"), (0.1, "aux_weight_0p1")),
    "Boundary loss weight": ((0, "no_edge_loss"), (0.025, "edge_weight_0p025"),
                             (0.05, "full"), (0.1, "edge_weight_0p1")),
}
SENSITIVITY_TEST_COUNTS = {"glas": 17, "cvc": 122}
for size, variant in SENSITIVITY_SWEEPS["KIK window size"]:
    if variant != "full":
        VARIANTS[variant] = (f"KIK 窗口边长 {size}", {
            f"architecture.kik.window_sizes.enc{stage}": size for stage in (2, 3, 4)
        })
for bce, variant in SENSITIVITY_SWEEPS["BCE/Dice ratio"]:
    if variant != "full":
        VARIANTS[variant] = (f"分割 BCE/Dice 配比 ({bce:g}, {1 - bce:g})", {
            "loss.segmentation.bce": bce, "loss.segmentation.dice": 1 - bce,
        })
for weight, variant in SENSITIVITY_SWEEPS["Auxiliary loss weight"]:
    if variant != "full":
        VARIANTS[variant] = (f"D3 辅助分割权重 {weight:g}", {"loss.weights.aux_d3": weight})
for weight, variant in SENSITIVITY_SWEEPS["Boundary loss weight"]:
    if variant not in VARIANTS:
        VARIANTS[variant] = (f"边界损失权重 {weight:g}", {"loss.weights.edge": weight})
SUITES["sensitivity"] = ("full", *(variant for points in SENSITIVITY_SWEEPS.values()
                                   for _, variant in points if variant != "full"))

TABLES = {
    "modules": ("baseline", "only_kik", "no_kik", "no_pbsf", "no_mgpg",
                "pbsf_to_attention", "mgpg_to_sobel", "kik_to_kan", "full"),
    "positions": ("deep2", "full", "deep4"),
    "kik_structure": ("inner_only", "outer_only", "fusion_feedback", "full"),
    "review": REVIEW_VARIANTS,
    "operators": SUITES["operators"],
}


def apply_ablation(full_config, variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown ablation {variant!r}; choose from {', '.join(VARIANTS)}")
    if full_config["name"] not in {"glas", "cvc"} or full_config["train"]["model_name"] != MAIN_MODEL_NAME:
        raise ValueError("These ablations apply only to CVC/GlaS and LINKAN")
    full = copy.deepcopy(full_config)
    for path, value in VARIANTS[variant][1].items():
        parts = path.split(".")
        section = full["train"]
        for part in parts[:-1]:
            section = section.setdefault(part, {})
        section[parts[-1]] = copy.deepcopy(value)
    full["effective"]["ablation"] = variant
    return full
