"""Ordinary local-convolution control for the WFR-Restormer candidate."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from archs.restormer import FeedForward, Restormer


class LocalResidualFeedForward(nn.Module):
    """GDFN plus a depthwise local residual branch and selectable projection initialization."""

    def __init__(self, base: FeedForward, kernel_size: int = 5,
                 projection_init: str = "zero") -> None:
        super().__init__()
        self.project_in = base.project_in
        self.dwconv = base.dwconv
        self.project_out = base.project_out
        channels = self.dwconv.in_channels
        if channels != self.project_in.out_channels:
            raise ValueError("unexpected Restormer GDFN channel layout")
        self.local = nn.Conv2d(
            channels, channels, kernel_size=kernel_size,
            padding=kernel_size // 2, groups=channels, bias=True,
        )
        self.delta = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        if projection_init == "zero":
            nn.init.zeros_(self.delta.weight)
            nn.init.zeros_(self.delta.bias)
        elif projection_init != "default":
            raise ValueError(f"unknown projection initialization: {projection_init}")
        self.projection_init = projection_init

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.project_in(x)
        local = self.dwconv(hidden)
        residual = self.local(hidden)
        hidden = local + self.delta(residual)
        x1, x2 = hidden.chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class LocalResidualRestormer(Restormer):
    """Local control with configurable kernel, insertion stages and projection initialization."""

    def __init__(self, *args, target_stages=("encoder_level2", "encoder_level3", "latent"),
                 kernel_size: int = 5, projection_init: str = "zero", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("local control requires a positive odd kernel size")
        if len(set(target_stages)) != len(target_stages):
            raise ValueError("target stages must be unique")
        if projection_init not in {"zero", "default"}:
            raise ValueError(f"unknown projection initialization: {projection_init}")
        self.local_target_stages = tuple(target_stages)
        self.local_settings = {"kernel_size": kernel_size, "projection_init": projection_init}
        for stage_name in self.local_target_stages:
            stage = getattr(self, stage_name)
            if not isinstance(stage, nn.Sequential) or not stage:
                raise ValueError(f"invalid target stage: {stage_name}")
            for block in stage:
                if not isinstance(block.ffn, FeedForward):
                    raise TypeError(f"unexpected FFN in {stage_name}")
                block.ffn = LocalResidualFeedForward(
                    block.ffn, kernel_size=kernel_size, projection_init=projection_init,
                )
