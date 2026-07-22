"""EDSR (Enhanced Deep Super-Resolution) — ×2 upscaler.

A lightweight EDSR variant: 16 residual blocks, 64 feature channels,
constant residual scaling of 0.1, and a single PixelShuffle upsampling stage.
This is the single source of truth for the architecture used by training,
inference and benchmarking.

Reference: Lim et al., "Enhanced Deep Residual Networks for Single Image
Super-Resolution", CVPRW 2017.
"""

import torch.nn as nn


class ResidualBlock(nn.Module):
    """Conv -> ReLU -> Conv with a scaled residual connection (res_scale=0.1)."""

    def __init__(self, num_features: int):
        super().__init__()
        self.conv1 = nn.Conv2d(num_features, num_features, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(num_features, num_features, kernel_size=3, padding=1)
        self.res_scale = 0.1

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        return x + out * self.res_scale


class EDSR(nn.Module):
    def __init__(self, num_channels: int = 3, num_features: int = 64,
                 num_blocks: int = 16, scale: int = 2):
        super().__init__()
        self.initial = nn.Conv2d(num_channels, num_features, kernel_size=3, padding=1)
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(num_features) for _ in range(num_blocks)]
        )
        self.conv_after_res = nn.Conv2d(num_features, num_features, kernel_size=3, padding=1)
        self.upsample = nn.Sequential(
            nn.Conv2d(num_features, num_features * (scale ** 2), kernel_size=3, padding=1),
            nn.PixelShuffle(scale),
        )
        self.final_conv = nn.Conv2d(num_features, num_channels, kernel_size=3, padding=1)

    def forward(self, x):
        initial = self.initial(x)
        res = self.res_blocks(initial)
        res = self.conv_after_res(res)
        out = initial + res
        out = self.upsample(out)
        out = self.final_conv(out)
        return out
