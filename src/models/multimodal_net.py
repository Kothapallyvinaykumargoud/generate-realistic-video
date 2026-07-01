"""
MultiModalVideoNet — The Full Model
────────────────────────────────────
This module wires all the pieces together into one nn.Module:

  [RGB]          → RGBEncoder   ──┐
  [Depth]        → DepthEncoder ──┤
  [Segmentation] → SegEncoder   ──┼──→ CrossAttentionFusion ──→ VideoDecoder ──→ [Generated Frame]
  [LiDAR]        → LiDAREncoder ──┘

Data flow:
  1. Each encoder independently processes its modality into a (B, hidden_dim) vector
  2. Fusion combines all four vectors using cross-attention → (B, hidden_dim)
  3. Decoder expands the fused vector back into a full RGB frame → (B, 3, 256, 256)

Parameter count (approximate, hidden_dim=256):
  Encoders:  ~2.8 M parameters total
  Fusion:    ~0.8 M parameters
  Decoder:   ~2.1 M parameters
  Total:     ~5.7 M — small enough to train on Colab T4 in minutes
"""

import torch
import torch.nn as nn
from typing import Optional

from .encoders import RGBEncoder, DepthEncoder, SegEncoder, LiDAREncoder
from .fusion import CrossAttentionFusion, ConcatFusion
from .decoder import VideoDecoder


class MultiModalVideoNet(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_seg_classes: int = 19,
        lidar_max_points: int = 1000,
        fusion_type: str = "attention",  # "attention" or "concat"
    ):
        super().__init__()

        # ── Encoders (one per modality) ───────────────────────────────────
        self.rgb_encoder   = RGBEncoder(hidden_dim=hidden_dim)
        self.depth_encoder = DepthEncoder(hidden_dim=hidden_dim)
        self.seg_encoder   = SegEncoder(num_classes=num_seg_classes, hidden_dim=hidden_dim)
        self.lidar_encoder = LiDAREncoder(in_dim=4, hidden_dim=hidden_dim)

        # ── Fusion ────────────────────────────────────────────────────────
        if fusion_type == "attention":
            self.fusion = CrossAttentionFusion(
                num_modalities=4,
                hidden_dim=hidden_dim,
                num_heads=num_heads,
            )
        else:
            self.fusion = ConcatFusion(num_modalities=4, hidden_dim=hidden_dim)

        self.fusion_type = fusion_type

        # ── Decoder ───────────────────────────────────────────────────────
        self.decoder = VideoDecoder(hidden_dim=hidden_dim)

    def forward(
        self,
        rgb: torch.Tensor,    # (B, 3, H, W)
        depth: torch.Tensor,  # (B, 1, H, W)
        seg: torch.Tensor,    # (B, num_classes, H, W)
        lidar: torch.Tensor,  # (B, N, 4)
    ) -> dict:
        """
        Full forward pass: 4 modalities → generated video frame.

        Returns dict with:
            'frame':          (B, 3, 256, 256)  generated RGB frame
            'fused_features': (B, hidden_dim)   fused representation
            'attn_weights':   (B, 4, 4) or None  attention weights (if fusion_type="attention")
        """
        # Step 1: Encode each modality independently
        f_rgb   = self.rgb_encoder(rgb)    # (B, hidden_dim)
        f_depth = self.depth_encoder(depth) # (B, hidden_dim)
        f_seg   = self.seg_encoder(seg)     # (B, hidden_dim)
        f_lidar = self.lidar_encoder(lidar) # (B, hidden_dim)

        # Step 2: Fuse
        modality_features = [f_rgb, f_depth, f_seg, f_lidar]

        if self.fusion_type == "attention":
            fused, attn_weights = self.fusion(modality_features)
        else:
            fused = self.fusion(modality_features)
            attn_weights = None

        # Step 3: Decode → generate frame
        frame = self.decoder(fused)  # (B, 3, 256, 256)

        return {
            "frame":          frame,
            "fused_features": fused,
            "attn_weights":   attn_weights,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model_from_config(config: dict) -> "MultiModalVideoNet":
    """Convenience constructor from a config dict (loaded from model_config.yaml)."""
    return MultiModalVideoNet(
        hidden_dim=config["model"]["hidden_dim"],
        num_heads=config["model"]["num_heads"],
        num_seg_classes=config["data"]["num_seg_classes"],
        lidar_max_points=config["data"]["lidar_max_points"],
    )
