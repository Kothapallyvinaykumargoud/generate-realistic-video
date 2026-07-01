"""
Modality Encoders
─────────────────
An encoder takes raw input data and compresses it into a compact feature vector.
Think of it like a "translator" — it translates sensor data into the language
the fusion module understands.

We have four encoders, one per modality:
  1. RGBEncoder       — learns visual appearance features from camera images
  2. DepthEncoder     — learns geometric shape features from depth maps
  3. SegEncoder       — learns semantic (what object) features from segmentation masks
  4. LiDAREncoder     — learns 3D spatial features from point clouds (PointNet-lite)

All encoders output the same shape: (batch, hidden_dim)
This is intentional — it makes fusion simple and modular.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Shared building block: a small convolutional block
# Conv2d → BatchNorm → ReLU  (a standard trio in CNN design)
# ─────────────────────────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


# ─────────────────────────────────────────────────────────────────────────────
# 1. RGB Encoder
#    Input:  (B, 3, H, W)   — 3-channel color image
#    Output: (B, hidden_dim) — learned visual features
# ─────────────────────────────────────────────────────────────────────────────

class RGBEncoder(nn.Module):
    """
    CNN that extracts visual appearance features from a color image.
    Architecture: 3 strided conv blocks → global average pooling → linear
    Each stride=2 block halves the spatial resolution (256→128→64→32).
    """

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.conv_layers = nn.Sequential(
            ConvBlock(3,   64,  stride=2),   # (B,  64, 128, 128)
            ConvBlock(64,  128, stride=2),   # (B, 128,  64,  64)
            ConvBlock(128, hidden_dim, stride=2),  # (B, 256,  32,  32)
        )
        self.pool = nn.AdaptiveAvgPool2d(1)  # (B, 256, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 4 and x.shape[1] == 3, (
            f"RGBEncoder expects (B, 3, H, W), got {tuple(x.shape)}"
        )
        feats = self.conv_layers(x)   # (B, hidden_dim, H/8, W/8)
        feats = self.pool(feats)      # (B, hidden_dim, 1, 1)
        return feats.flatten(1)       # (B, hidden_dim)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Depth Encoder
#    Input:  (B, 1, H, W)   — single-channel depth map (meters, normalized)
#    Output: (B, hidden_dim) — learned geometry features
# ─────────────────────────────────────────────────────────────────────────────

class DepthEncoder(nn.Module):
    """
    Same architecture as RGBEncoder but with 1 input channel.
    Depth is a single-channel image (grayscale), so we just change in_ch from 3→1.
    This teaches an important lesson: encoder architectures are reusable!
    """

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.conv_layers = nn.Sequential(
            ConvBlock(1,   64,  stride=2),
            ConvBlock(64,  128, stride=2),
            ConvBlock(128, hidden_dim, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 4 and x.shape[1] == 1, (
            f"DepthEncoder expects (B, 1, H, W), got {tuple(x.shape)}"
        )
        feats = self.conv_layers(x)
        feats = self.pool(feats)
        return feats.flatten(1)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Segmentation Encoder
#    Input:  (B, num_classes, H, W) — one-hot encoded class map
#    Output: (B, hidden_dim)        — learned semantic features
# ─────────────────────────────────────────────────────────────────────────────

class SegEncoder(nn.Module):
    """
    Encodes a semantic segmentation mask (which object class is at each pixel).
    Input is one-hot encoded: each channel = one class (road, car, sky, etc.)
    The first 1×1 conv projects from num_classes→64 before the main CNN.
    """

    def __init__(self, num_classes: int = 19, hidden_dim: int = 256):
        super().__init__()
        self.proj = nn.Conv2d(num_classes, 64, kernel_size=1)  # 1×1 conv = channel mixer
        self.conv_layers = nn.Sequential(
            ConvBlock(64,  128, stride=2),
            ConvBlock(128, hidden_dim, stride=2),
            ConvBlock(hidden_dim, hidden_dim, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 4, (
            f"SegEncoder expects (B, num_classes, H, W), got {tuple(x.shape)}"
        )
        x = F.relu(self.proj(x))   # project channels: (B, num_classes, H, W) → (B, 64, H, W)
        feats = self.conv_layers(x)
        feats = self.pool(feats)
        return feats.flatten(1)


# ─────────────────────────────────────────────────────────────────────────────
# 4. LiDAR Encoder (PointNet-lite)
#    Input:  (B, N, 4)       — N points, each (x, y, z, intensity)
#    Output: (B, hidden_dim) — learned 3D spatial features
#
#    How PointNet works (simplified):
#      Step 1: Apply the SAME MLP to every point independently (per-point features)
#      Step 2: Take the MAX across all points (global max-pooling)
#    This gives a global descriptor that is ORDER-INVARIANT (doesn't matter what
#    order the points are in — same result). This is the key PointNet insight.
# ─────────────────────────────────────────────────────────────────────────────

class LiDAREncoder(nn.Module):
    """
    PointNet-lite for LiDAR point clouds.
    Key property: order-invariant — the output doesn't change if you shuffle the points.
    This is essential for point clouds since LiDAR returns have no natural ordering.
    """

    def __init__(self, in_dim: int = 4, hidden_dim: int = 256):
        super().__init__()
        # Shared MLP — applied to each point independently
        # Implemented as 1D convolutions (equivalent to per-point linear layers)
        self.mlp = nn.Sequential(
            nn.Conv1d(in_dim, 64,  kernel_size=1),  # (B, 4, N) → (B, 64, N)
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=1),       # (B, 64, N) → (B, 128, N)
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, hidden_dim, kernel_size=1),  # (B, 128, N) → (B, 256, N)
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3 and x.shape[2] == 4, (
            f"LiDAREncoder expects (B, N, 4), got {tuple(x.shape)}"
        )
        x = x.permute(0, 2, 1)         # (B, N, 4) → (B, 4, N)  for Conv1d
        feats = self.mlp(x)             # (B, hidden_dim, N)
        feats = feats.max(dim=2).values # global max-pool → (B, hidden_dim)
        return feats
