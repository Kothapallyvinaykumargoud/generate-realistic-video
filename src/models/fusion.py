"""
Multimodal Fusion
─────────────────
After the encoders produce one feature vector per modality, we need to COMBINE them.
This is called "fusion". Two approaches are implemented here:

  1. ConcatFusion       — Simple: just stack all feature vectors side by side.
                          Fast to compute, but treats every modality equally.

  2. CrossAttentionFusion — Smart: uses attention to learn WHICH modalities to trust
                          more for each part of the output. For example, when the
                          scene is foggy (bad RGB), the model can learn to rely more
                          on LiDAR depth.

Why attention?
  Attention is the core mechanism behind Transformers (GPT, BERT, etc.).
  The idea: given a "query", how much should I "attend" to each "key-value" pair?
  Here, each modality feature is both a query AND a key-value — they cross-attend to
  each other, hence "cross-attention".

  weight = softmax(Q @ K.T / sqrt(d))   — how much to attend
  output = weight @ V                   — weighted combination
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


# ─────────────────────────────────────────────────────────────────────────────
# 1. Concatenation Fusion (baseline — simple but not learnable per-modality)
# ─────────────────────────────────────────────────────────────────────────────

class ConcatFusion(nn.Module):
    """
    Concatenate all modality features and project to hidden_dim.
    Input:  list of tensors, each (B, hidden_dim)
    Output: (B, hidden_dim)
    """

    def __init__(self, num_modalities: int = 4, hidden_dim: int = 256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(num_modalities * hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, modality_features: List[torch.Tensor]) -> torch.Tensor:
        x = torch.cat(modality_features, dim=1)  # (B, num_modalities * hidden_dim)
        return self.proj(x)                       # (B, hidden_dim)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Cross-Attention Fusion (the smart version)
# ─────────────────────────────────────────────────────────────────────────────

class CrossAttentionFusion(nn.Module):
    """
    Multi-head cross-attention across modality feature vectors.

    Each modality feature becomes a "token" in a sequence.
    Attention lets each token query all other tokens to decide how much
    to borrow from them.

    Input:  list of M tensors, each (B, hidden_dim)
    Output: (B, hidden_dim)

    Internally:
      - Stack features → (B, M, hidden_dim)  [M = number of modalities]
      - Run multi-head self-attention across the M tokens
      - Average pool the M attended tokens → (B, hidden_dim)
    """

    def __init__(
        self,
        num_modalities: int = 4,
        hidden_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert hidden_dim % num_heads == 0, (
            f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
        )

        # Learnable position-like embeddings so the model knows "which modality" each token is
        # (RGB token, depth token, seg token, lidar token)
        self.modality_embeddings = nn.Parameter(
            torch.randn(num_modalities, hidden_dim) * 0.02
        )

        # PyTorch's built-in multi-head attention
        # batch_first=True means input shape is (B, seq_len, dim) — more intuitive
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.norm = nn.LayerNorm(hidden_dim)

        # Final projection after attention
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

        self.num_modalities = num_modalities
        self.hidden_dim = hidden_dim

    def forward(
        self, modality_features: List[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            fused:   (B, hidden_dim) — fused multimodal representation
            weights: (B, M, M)      — attention weight matrix for visualization
                                      weights[b, i, j] = how much modality i attended to modality j
        """
        assert len(modality_features) == self.num_modalities, (
            f"Expected {self.num_modalities} modalities, got {len(modality_features)}"
        )

        B = modality_features[0].shape[0]

        # Stack into sequence: (B, M, hidden_dim)
        x = torch.stack(modality_features, dim=1)

        # Add modality embeddings (broadcast over batch)
        x = x + self.modality_embeddings.unsqueeze(0)  # (B, M, hidden_dim)

        # Self-attention: each modality attends to all others
        attn_out, weights = self.attn(x, x, x)  # Q=K=V=x  →  (B, M, hidden_dim)

        # Residual connection + layer norm (standard Transformer pattern)
        attn_out = self.norm(attn_out + x)

        # Average pool across the M modality tokens → single vector
        fused = attn_out.mean(dim=1)           # (B, hidden_dim)
        fused = self.out_proj(fused)            # (B, hidden_dim)

        return fused, weights  # return weights so we can visualize them


# ─────────────────────────────────────────────────────────────────────────────
# Convenience wrapper: choose fusion type by name
# ─────────────────────────────────────────────────────────────────────────────

def build_fusion(fusion_type: str = "attention", **kwargs) -> nn.Module:
    """
    Args:
        fusion_type: "attention" or "concat"
    """
    if fusion_type == "attention":
        return CrossAttentionFusion(**kwargs)
    elif fusion_type == "concat":
        return ConcatFusion(**kwargs)
    else:
        raise ValueError(f"Unknown fusion_type: {fusion_type}. Choose 'attention' or 'concat'.")
