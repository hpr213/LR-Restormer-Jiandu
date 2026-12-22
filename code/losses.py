"""Differentiable proxies for the frozen hard-ink evaluation metrics.

Images use NCHW layout and the [0, 1] intensity scale. Target masks and the
lost-skeleton mask are discrete and detached; only the predicted soft ink
response participates in backpropagation.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from skimage.morphology import skeletonize

OFFSET = 35.0 / 255.0


def median_per_image(images: torch.Tensor) -> torch.Tensor:
    """NumPy-compatible median: average the two central values for even N."""
    values = images.flatten(1).sort(dim=1).values
    middle = values.shape[1] // 2
    if values.shape[1] % 2:
        median = values[:, middle]
    else:
        median = (values[:, middle - 1] + values[:, middle]) * 0.5
    return median[:, None, None, None]


def ink_mask(images: torch.Tensor) -> torch.Tensor:
    """I(z): exact uint8-scale thresholding, matching metrics.mask."""
    # Inputs and targets originate from uint8 arrays. Comparing on the 0--255
    # scale avoids boundary drift from subtracting 35/255 in float32.
    scaled = images * 255.0
    background = median_per_image(scaled)
    return scaled < background - 35.0


def soft_ink_response(prediction: torch.Tensor, tau: float) -> torch.Tensor:
    """P_tau with a stop-gradient median and a differentiable prediction path."""
    if tau <= 0:
        raise ValueError("loss temperature tau must be positive")
    with torch.no_grad():
        background = median_per_image(prediction)
    return torch.sigmoid((background - OFFSET - prediction) / tau)


def _lost_skeleton(target_mask: torch.Tensor, input_mask: torch.Tensor) -> torch.Tensor:
    """S(G) intersect X_I^c, using the same skimage skeleton as evaluation."""
    target_numpy = target_mask.detach().cpu().numpy()[:, 0]
    input_numpy = input_mask.detach().cpu().numpy()[:, 0]
    lost = np.stack([
        skeletonize(target) & ~original
        for target, original in zip(target_numpy, input_numpy)
    ])
    return torch.from_numpy(lost[:, None]).to(device=target_mask.device)


def l1_training_loss(prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    """The legacy objective, kept in its original reduction and dtype."""
    loss = F.l1_loss(prediction, target)
    return loss, {"l1": float(loss.detach())}


def bamboo_slip_structure_loss(
    prediction: torch.Tensor,
    original: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float = 0.2,
    beta: float = 0.2,
    threshold_offset: float = 35.0,
    radius: int = 2,
    slope: float = 20.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """The user-provided L1 + missing-region L1 + false-ink objective.

    This intentionally follows the supplied implementation, including soft
    target/input masks, whole-image reductions, and the prediction-median path.
    """
    if min(alpha, beta) < 0 or threshold_offset < 0 or radius < 0 or slope <= 0:
        raise ValueError("invalid BambooSlipStructureLoss hyperparameters")
    loss_l1 = F.l1_loss(prediction, target)
    batch = prediction.shape[0]
    med_pred = torch.median(prediction.view(batch, -1), dim=1, keepdim=True)[0].view(batch, 1, 1, 1)
    med_true = torch.median(target.view(batch, -1), dim=1, keepdim=True)[0].view(batch, 1, 1, 1)
    med_input = torch.median(original.view(batch, -1), dim=1, keepdim=True)[0].view(batch, 1, 1, 1)
    threshold = threshold_offset / 255.0
    p_ink = torch.sigmoid(slope * ((med_pred - threshold) - prediction))
    true_ink = torch.sigmoid(slope * ((med_true - threshold) - target))
    input_ink = torch.sigmoid(slope * ((med_input - threshold) - original))
    missing_region = torch.clamp(true_ink - input_ink, min=0.0)
    loss_cov = torch.mean(missing_region * torch.abs(prediction - target))
    dilated_true_ink = F.max_pool2d(
        true_ink, kernel_size=2 * radius + 1, stride=1, padding=radius)
    background_mask = torch.clamp(1.0 - dilated_true_ink, min=0.0)
    loss_false = torch.mean(background_mask * p_ink)
    loss_total = loss_l1 + alpha * loss_cov + beta * loss_false
    return loss_total, {
        "l1": float(loss_l1.detach()),
        "coverage_region_l1": float(loss_cov.detach()),
        "false_ink": float(loss_false.detach()),
    }


def joint_training_loss(
    prediction: torch.Tensor,
    original: torch.Tensor,
    target: torch.Tensor,
    *,
    lambda_c: float,
    lambda_h0: float,
    lambda_h2: float,
    tau: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """L1 + lambda_C L_C + lambda_0 L_H0 + lambda_2 L_H2.

    All reductions follow the proposed formula: L1 and false-ink terms average
    over every image; coverage averages only over images with nonempty L.
    """
    if min(lambda_c, lambda_h0, lambda_h2) < 0:
        raise ValueError("joint-loss weights must be nonnegative")
    if prediction.shape != target.shape or prediction.shape != original.shape:
        raise ValueError("prediction, original and target shapes must match")
    if prediction.ndim != 4 or prediction.shape[1] != 1:
        raise ValueError("expected single-channel NCHW images")
    if not prediction.is_floating_point() or prediction.dtype != torch.float32:
        raise TypeError("joint loss expects float32 predictions")

    target_mask = ink_mask(target)
    input_mask = ink_mask(original)
    lost = _lost_skeleton(target_mask, input_mask).to(dtype=prediction.dtype)
    target_float = target_mask.to(dtype=prediction.dtype)
    tolerant_target = F.max_pool2d(target_float, kernel_size=5, stride=1, padding=2)
    response = soft_ink_response(prediction, tau)

    dimensions = (1, 2, 3)
    per_image_l1 = F.l1_loss(prediction, target, reduction="none").mean(dim=dimensions)
    lost_count = lost.sum(dim=dimensions)
    valid_coverage = lost_count > 0
    if valid_coverage.any():
        coverage = ((lost * (1.0 - response)).sum(dim=dimensions)[valid_coverage]
                    / lost_count[valid_coverage]).mean()
    else:
        coverage = prediction.sum() * 0.0

    denominator = target_float.sum(dim=dimensions).clamp(min=1.0)
    strict_false_ink = ((response * (1.0 - target_float)).sum(dim=dimensions)
                        / denominator).mean()
    tolerant_false_ink = ((response * (1.0 - tolerant_target)).sum(dim=dimensions)
                          / denominator).mean()
    mean_l1 = per_image_l1.mean()
    total = (mean_l1 + lambda_c * coverage + lambda_h0 * strict_false_ink
             + lambda_h2 * tolerant_false_ink)
    components = {
        "l1": float(mean_l1.detach()),
        "coverage": float(coverage.detach()),
        "h0": float(strict_false_ink.detach()),
        "h2": float(tolerant_false_ink.detach()),
        "coverage_valid_images": int(valid_coverage.sum().item()),
    }
    return total, components


def lbci_training_loss(
    prediction: torch.Tensor,
    original: torch.Tensor,
    target: torch.Tensor,
    *,
    lambda_c: float,
    lambda_h0: float,
    lambda_h2: float,
    tau: float,
    epsilon: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Log-barrier coverage-ink objective using only C, H0 and H2 proxies.

    No L1 or other reconstruction term is included. Coverage enters as a
    negative logarithmic reward; both false-ink ratios enter as log(1+H)
    penalties, which remain finite even when a ratio exceeds one.
    """
    if min(lambda_c, lambda_h0, lambda_h2) < 0:
        raise ValueError("LBCI weights must be nonnegative")
    if tau <= 0 or epsilon <= 0:
        raise ValueError("LBCI tau and epsilon must be positive")
    if prediction.shape != target.shape or prediction.shape != original.shape:
        raise ValueError("prediction, original and target shapes must match")
    if prediction.ndim != 4 or prediction.shape[1] != 1 or prediction.dtype != torch.float32:
        raise ValueError("LBCI expects single-channel NCHW float32 tensors")

    target_mask = ink_mask(target)
    input_mask = ink_mask(original)
    lost = _lost_skeleton(target_mask, input_mask).to(dtype=prediction.dtype)
    target_float = target_mask.to(dtype=prediction.dtype)
    tolerant_target = F.max_pool2d(target_float, kernel_size=5, stride=1, padding=2)
    response = soft_ink_response(prediction, tau)
    dimensions = (1, 2, 3)

    lost_count = lost.sum(dim=dimensions)
    valid_coverage = lost_count > 0
    if valid_coverage.any():
        soft_coverage = ((lost * response).sum(dim=dimensions)[valid_coverage]
                         / lost_count[valid_coverage])
        coverage_objective = -torch.log(soft_coverage.clamp(min=0.0) + epsilon).mean()
        mean_coverage = soft_coverage.mean()
    else:
        coverage_objective = prediction.sum() * 0.0
        mean_coverage = prediction.sum() * 0.0

    denominator = target_float.sum(dim=dimensions).clamp(min=1.0)
    strict_ratio = ((response * (1.0 - target_float)).sum(dim=dimensions)
                    / denominator)
    tolerant_ratio = ((response * (1.0 - tolerant_target)).sum(dim=dimensions)
                      / denominator)
    strict_objective = torch.log1p(strict_ratio).mean()
    tolerant_objective = torch.log1p(tolerant_ratio).mean()
    total = (lambda_c * coverage_objective + lambda_h0 * strict_objective
             + lambda_h2 * tolerant_objective)
    components = {
        "coverage": float(mean_coverage.detach()),
        "h0": float(strict_ratio.mean().detach()),
        "h2": float(tolerant_ratio.mean().detach()),
        "coverage_log": float(coverage_objective.detach()),
        "h0_log": float(strict_objective.detach()),
        "h2_log": float(tolerant_objective.detach()),
        "coverage_valid_images": int(valid_coverage.sum().item()),
    }
    return total, components



def multithreshold_lbci_training_loss(
    prediction: torch.Tensor,
    original: torch.Tensor,
    target: torch.Tensor,
    *,
    lambda_c: float,
    lambda_h0: float,
    lambda_h2: float,
    tau: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """C/H0/H2-only objective at the protocol's 25/35/45 thresholds.

    Unlike single-threshold LBCI, each soft prediction response is anchored to
    the detached *target* median. This removes the global intensity-shift
    invariance of a prediction-median proxy. No pixel, gradient, frequency or
    other reconstruction loss is introduced.
    """
    if min(lambda_c, lambda_h0, lambda_h2) < 0:
        raise ValueError("multi-threshold LBCI weights must be nonnegative")
    if tau <= 0:
        raise ValueError("multi-threshold LBCI tau must be positive")
    if prediction.shape != target.shape or prediction.shape != original.shape:
        raise ValueError("prediction, original and target shapes must match")
    if prediction.ndim != 4 or prediction.shape[1] != 1 or prediction.dtype != torch.float32:
        raise ValueError("multi-threshold LBCI expects NCHW float32 tensors")

    dimensions = (1, 2, 3)
    total = prediction.sum() * 0.0
    components: dict[str, float | int] = {}
    with torch.no_grad():
        target_background = median_per_image(target)
        input_background = median_per_image(original)
    for offset in (25, 35, 45):
        threshold = offset / 255.0
        target_mask = ((target * 255.0) < (target_background * 255.0 - offset))
        input_mask = ((original * 255.0) < (input_background * 255.0 - offset))
        lost = _lost_skeleton(target_mask, input_mask).to(dtype=prediction.dtype)
        target_float = target_mask.to(dtype=prediction.dtype)
        tolerant_target = F.max_pool2d(target_float, kernel_size=5, stride=1, padding=2)
        response = torch.sigmoid((target_background - threshold - prediction) / tau)

        lost_count = lost.sum(dim=dimensions)
        valid_coverage = lost_count > 0
        if valid_coverage.any():
            soft_coverage = ((lost * response).sum(dim=dimensions)[valid_coverage]
                             / lost_count[valid_coverage])
            coverage_objective = (1.0 - soft_coverage).mean()
            mean_coverage = soft_coverage.mean()
        else:
            coverage_objective = prediction.sum() * 0.0
            mean_coverage = prediction.sum() * 0.0

        denominator = target_float.sum(dim=dimensions).clamp(min=1.0)
        strict_ratio = ((response * (1.0 - target_float)).sum(dim=dimensions)
                        / denominator).mean()
        tolerant_ratio = ((response * (1.0 - tolerant_target)).sum(dim=dimensions)
                          / denominator).mean()
        threshold_total = (lambda_c * coverage_objective + lambda_h0 * strict_ratio
                           + lambda_h2 * tolerant_ratio)
        total = total + threshold_total / 3.0
        components[f"coverage_{offset}"] = float(mean_coverage.detach())
        components[f"h0_{offset}"] = float(strict_ratio.detach())
        components[f"h2_{offset}"] = float(tolerant_ratio.detach())
        components[f"valid_{offset}"] = int(valid_coverage.sum().item())
    return total, components
