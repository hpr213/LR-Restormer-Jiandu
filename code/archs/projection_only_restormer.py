"""Capacity-matched control for the LR-GDFN depthwise branch.

The added zero-initialized 1x1 projection has the same input/output channels
and insertion sites as LR-GDFN. Its input is the original GDFN projection;
there is no new independent 3x3 depthwise convolution.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from archs.restormer import FeedForward, Restormer


class ProjectionOnlyFeedForward(nn.Module):
    """Original GDFN plus an equally wide, zero-initialized 1x1 branch."""

    def __init__(self, base: FeedForward) -> None:
        super().__init__()
        self.project_in = base.project_in
        self.dwconv = base.dwconv
        self.project_out = base.project_out
        channels = self.dwconv.in_channels
        if channels != self.project_in.out_channels:
            raise ValueError("unexpected Restormer GDFN channel layout")
        self.delta = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.project_in(x)
        original_local = self.dwconv(projected)
        hidden = original_local + self.delta(projected)
        x1, x2 = hidden.chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class ProjectionOnlyRestormer(Restormer):
    """Control with the same 20 GDFN insertion sites as LR-Restormer."""

    def __init__(self, *args, target_stages=("encoder_level2", "encoder_level3", "latent"),
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if tuple(target_stages) != ("encoder_level2", "encoder_level3", "latent"):
            raise ValueError("the capacity control uses exactly the LR-GDFN insertion stages")
        replaced = 0
        for stage_name in target_stages:
            stage = getattr(self, stage_name)
            if not isinstance(stage, nn.Sequential) or not stage:
                raise ValueError(f"invalid target stage: {stage_name}")
            for block in stage:
                if not isinstance(block.ffn, FeedForward):
                    raise TypeError(f"unexpected FFN in {stage_name}")
                block.ffn = ProjectionOnlyFeedForward(block.ffn)
                replaced += 1
        if replaced != 20:
            raise ValueError(f"expected 20 substituted GDFNs, found {replaced}")
