import math

import torch
import torch.nn.functional as F
from torch import nn


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, logits, targets):
        logits = logits.float()
        probs = torch.sigmoid(logits).contiguous().flatten(1)
        targets = targets.float().contiguous().flatten(1)
        intersection = (probs * targets).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (
            probs.sum(dim=1) + targets.sum(dim=1) + self.smooth
        )
        return 1.0 - dice.mean()


def boundary_target(mask, kernel_size=3):
    kernel_size = int(kernel_size)
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("loss.edge_kernel_size must be an odd integer >= 3.")
    padding = kernel_size // 2
    mask = (mask > 0.5).float()
    dilation = F.max_pool2d(mask, kernel_size, stride=1, padding=padding)
    erosion = -F.max_pool2d(-mask, kernel_size, stride=1, padding=padding)
    return (dilation - erosion).clamp_(0.0, 1.0)


class UnifiedSegmentationLoss(nn.Module):
    """Common loss for LINKAN and all comparison models."""

    def __init__(self, config):
        super().__init__()
        segmentation = config.get("segmentation") or {}
        self.bce_weight = float(segmentation.get("bce", 0.5))
        self.dice_weight = float(segmentation.get("dice", 1.0))
        self.pos_weight_value = float(segmentation.get("pos_weight", 1.0))
        edge = config.get("edge") or {}
        self.edge_bce_weight = float(edge.get("bce", self.bce_weight))
        self.edge_dice_weight = float(edge.get("dice", self.dice_weight))
        self.edge_pos_weight_value = float(edge.get("pos_weight", self.pos_weight_value))
        self.weights = {
            name: float(value)
            for name, value in (config.get("weights") or {}).items()
        }
        self.normalize_active_loss_weights = bool(config.get("normalize_active_loss_weights", False))
        self.reference_weight_sum = sum(
            self.weights.get(name, 0.0)
            for name in ("main", "aux_d2", "aux_d3", "edge", "coarse")
        )
        self.edge_kernel_size = int(config.get("edge_kernel_size", 3))
        self.dice = DiceLoss()

    @staticmethod
    def _resize(logits, target):
        if logits.shape[-2:] == target.shape[-2:]:
            return logits
        return F.interpolate(logits, size=target.shape[-2:], mode="bilinear", align_corners=False)

    def _segmentation(
        self,
        logits,
        target,
        *,
        bce_weight=None,
        dice_weight=None,
        pos_weight_value=None,
    ):
        logits = self._resize(logits, target)
        logits = logits.float()
        target = target.float()
        bce_weight = self.bce_weight if bce_weight is None else float(bce_weight)
        dice_weight = self.dice_weight if dice_weight is None else float(dice_weight)
        pos_weight_value = self.pos_weight_value if pos_weight_value is None else float(pos_weight_value)
        pos_weight = logits.new_tensor([pos_weight_value])
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
        return bce_weight * bce + dice_weight * self.dice(logits, target)

    def _edge_segmentation(self, logits, target):
        return self._segmentation(
            logits,
            target,
            bce_weight=self.edge_bce_weight,
            dice_weight=self.edge_dice_weight,
            pos_weight_value=self.edge_pos_weight_value,
        )

    def forward(self, output, target):
        if not isinstance(output, dict) or "main" not in output:
            raise TypeError("Models must return the unified output dictionary.")
        target = target.float()
        zero = output["main"].sum() * 0.0
        components = {}
        active = {}
        supervised_tensors = []

        def register_prediction(name, value):
            if value is None:
                return
            identity = (value.device, value.data_ptr(), tuple(value.shape), value.storage_offset())
            for previous_name, previous_identity in supervised_tensors:
                if identity == previous_identity:
                    raise ValueError(
                        f"Prediction tensor is supervised more than once: {previous_name} and {name}."
                    )
            supervised_tensors.append((name, identity))

        register_prediction("main", output["main"])
        components["main"] = self._segmentation(output["main"], target)
        active["main"] = True
        for name in ("aux_d2", "aux_d3"):
            value = output.get(name)
            register_prediction(name, value)
            components[name] = self._segmentation(value, target) if value is not None else zero
            active[name] = value is not None

        edge_logits = output.get("edge_logits")
        register_prediction("edge", edge_logits)
        if edge_logits is None:
            components["edge"] = zero
            active["edge"] = False
        else:
            edge = boundary_target(target, self.edge_kernel_size)
            components["edge"] = self._edge_segmentation(edge_logits, edge)
            active["edge"] = True

        coarse_values = output.get("coarse_logits")
        if coarse_values is None:
            components["coarse"] = zero
            active["coarse"] = False
        else:
            if torch.is_tensor(coarse_values):
                coarse_values = (coarse_values,)
            coarse_values = tuple(coarse_values)
            for index, value in enumerate(coarse_values):
                register_prediction(f"coarse[{index}]", value)
            coarse_losses = [self._segmentation(value, target) for value in coarse_values]
            components["coarse"] = torch.stack(coarse_losses).mean() if coarse_losses else zero
            active["coarse"] = bool(coarse_losses)

        active_weights = {
            name: self.weights.get(name, 0.0) if active.get(name, False) else 0.0
            for name in ("main", "aux_d2", "aux_d3", "edge", "coarse")
        }
        active_weight_sum = sum(active_weights.values())
        weighted_total = sum(active_weights[name] * components[name] for name in active_weights)
        loss_scale = 1.0
        if self.normalize_active_loss_weights and active_weight_sum > 0.0:
            loss_scale = self.reference_weight_sum / active_weight_sum
        total = weighted_total * loss_scale
        for name, weight in active_weights.items():
            components[f"active_weight_{name}"] = zero.new_tensor(weight)
        components["active_weight_sum"] = zero.new_tensor(active_weight_sum)
        components["loss_scale"] = zero.new_tensor(loss_scale)
        model_aux = output.get("model_aux_loss")
        if model_aux is not None:
            weight = float(output.get("model_aux_weight", 1.0))
            if (not torch.is_tensor(model_aux) or model_aux.ndim != 0
                    or not torch.isfinite(model_aux).item() or not math.isfinite(weight) or weight < 0):
                raise ValueError("Model auxiliary loss must be a finite scalar with a nonnegative finite weight.")
            total = total + weight * model_aux
            components["model_aux"] = model_aux
            components["active_weight_model_aux"] = zero.new_tensor(weight)
        components["total"] = total
        return total, components


def build_loss(cfg):
    return UnifiedSegmentationLoss(cfg["loss"])
