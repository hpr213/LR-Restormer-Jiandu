"""Wavelet-frequency residual (WFR) branches inside an official Restormer.

The official Restormer is fully constructed before any WFR module is added.
This preserves the initialization RNG stream and every original parameter.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from archs.restormer import FeedForward, Restormer
from archs.wtconv_official import WTConv2d


class WFRFeedForward(nn.Module):
    """Original GDFN plus a zero-projected, depthwise WTConv residual branch."""

    def __init__(self, base: FeedForward, kernel_size: int = 5,
                 wt_levels: int = 2, wt_type: str = "db1") -> None:
        super().__init__()
        # Keep the original module names so pretrained/shared Restormer state
        # dictionaries retain keys such as ffn.project_in.weight.
        self.project_in = base.project_in
        self.dwconv = base.dwconv
        self.project_out = base.project_out
        channels = self.dwconv.in_channels
        if channels != self.project_in.out_channels:
            raise ValueError("unexpected Restormer GDFN channel layout")
        self.wtconv = WTConv2d(
            channels, channels, kernel_size=kernel_size,
            wt_levels=wt_levels, wt_type=wt_type,
        )
        self.delta = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.project_in(x)
        local = self.dwconv(hidden)
        wavelet = self.wtconv(hidden)
        hidden = local + self.delta(wavelet)
        x1, x2 = hidden.chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class WFRRestormer(Restormer):
    """Restormer with WFR only in encoder levels 2/3 and the latent stage."""

    def __init__(self, *args, target_stages=("encoder_level2", "encoder_level3", "latent"),
                 kernel_size: int = 5, wt_levels: int = 2, wt_type: str = "db1",
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if wt_levels < 1 or kernel_size < 1:
            raise ValueError("WTConv levels and kernel size must be positive")
        if len(set(target_stages)) != len(target_stages):
            raise ValueError("target stages must be unique")
        self.wfr_target_stages = tuple(target_stages)
        self.wfr_settings = {
            "kernel_size": kernel_size, "wt_levels": wt_levels, "wt_type": wt_type,
        }
        for stage_name in self.wfr_target_stages:
            stage = getattr(self, stage_name)
            if not isinstance(stage, nn.Sequential) or not stage:
                raise ValueError(f"invalid target stage: {stage_name}")
            for block in stage:
                if not isinstance(block.ffn, FeedForward):
                    raise TypeError(f"unexpected FFN in {stage_name}")
                block.ffn = WFRFeedForward(
                    block.ffn, kernel_size=kernel_size,
                    wt_levels=wt_levels, wt_type=wt_type,
                )
