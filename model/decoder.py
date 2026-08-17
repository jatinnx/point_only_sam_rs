"""Lightweight semantic decoder head on top of SAM image features."""
import torch.nn as nn
import torch.nn.functional as F


class SemanticDecoder(nn.Module):
    """(1, 256, H, W) SAM features -> (1, C, out_size, out_size) logits."""

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1),
            nn.GroupNorm(32, 256),
            nn.GELU(),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.GroupNorm(16, 128),
            nn.GELU(),
            nn.Conv2d(128, num_classes, 1),
        )

    def forward(self, feat, out_size):
        x = self.net(feat)
        return F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
