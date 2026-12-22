"""Four zero-initialized residual variants for controlled Restormer screening.

The basic operators are established building blocks. These classes define our
specific GDFN integrations; they do not claim invention of the base operators.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from archs.restormer import FeedForward, Restormer


class ResidualVariantFeedForward(nn.Module):
    """Restormer GDFN with one selectable, zero-initialized residual mechanism."""

    VALID_VARIANTS = {"multiscale", "channel", "spatial", "strip"}

    def __init__(self, base: FeedForward, variant: str) -> None:
        super().__init__()
        if variant not in self.VALID_VARIANTS:
            raise ValueError(f"unknown residual variant: {variant}")
        self.variant = variant
        self.project_in = base.project_in
        self.dwconv = base.dwconv
        self.project_out = base.project_out
        channels = self.dwconv.in_channels
        if channels != self.project_in.out_channels:
            raise ValueError("unexpected Restormer GDFN channel layout")

        if variant == "multiscale":
            self.local_5x5 = nn.Conv2d(
                channels, channels, 5, padding=2, groups=channels, bias=True)
            self.local_3x3_d2 = nn.Conv2d(
                channels, channels, 3, padding=2, dilation=2,
                groups=channels, bias=True)
            self.delta = nn.Conv2d(channels, channels, 1, bias=True)
        elif variant == "channel":
            reduced = max(8, channels // 4)
            self.channel_reduce = nn.Conv2d(channels, reduced, 1, bias=True)
            self.delta = nn.Conv2d(reduced, channels, 1, bias=True)
        elif variant == "spatial":
            self.delta = nn.Conv2d(2, 1, 7, padding=3, bias=True)
        elif variant == "strip":
            self.horizontal = nn.Conv2d(
                channels, channels, (1, 7), padding=(0, 3),
                groups=channels, bias=True)
            self.vertical = nn.Conv2d(
                channels, channels, (7, 1), padding=(3, 0),
                groups=channels, bias=True)
            self.delta = nn.Conv2d(channels, channels, 1, bias=True)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.project_in(x)
        local = self.dwconv(projected)
        if self.variant == "multiscale":
            residual = self.local_5x5(projected) + self.local_3x3_d2(projected)
            hidden = local + self.delta(residual)
        elif self.variant == "channel":
            descriptor = F.adaptive_avg_pool2d(projected, 1)
            scale = 2.0 * torch.sigmoid(
                self.delta(F.gelu(self.channel_reduce(descriptor))))
            hidden = local * scale
        elif self.variant == "spatial":
            descriptor = torch.cat(
                (projected.mean(dim=1, keepdim=True),
                 projected.amax(dim=1, keepdim=True)), dim=1)
            scale = 2.0 * torch.sigmoid(self.delta(descriptor))
            hidden = local * scale
        else:
            residual = self.horizontal(projected) + self.vertical(projected)
            hidden = local + self.delta(residual)
        x1, x2 = hidden.chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class ResidualVariantRestormer(Restormer):
    """Restormer with the selected residual mechanism in the same 20 FFNs."""

    def __init__(self, *args, variant: str,
                 target_stages=("encoder_level2", "encoder_level3", "latent"),
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if variant not in ResidualVariantFeedForward.VALID_VARIANTS:
            raise ValueError(f"unknown residual variant: {variant}")
        if len(set(target_stages)) != len(target_stages):
            raise ValueError("target stages must be unique")
        self.residual_variant = variant
        self.residual_target_stages = tuple(target_stages)
        for stage_name in self.residual_target_stages:
            stage = getattr(self, stage_name)
            if not isinstance(stage, nn.Sequential) or not stage:
                raise ValueError(f"invalid target stage: {stage_name}")
            for block in stage:
                if not isinstance(block.ffn, FeedForward):
                    raise TypeError(f"unexpected FFN in {stage_name}")
                block.ffn = ResidualVariantFeedForward(block.ffn, variant)
