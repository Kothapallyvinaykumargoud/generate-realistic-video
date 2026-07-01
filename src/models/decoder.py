"""
Video Frame Decoder
───────────────────
A decoder does the opposite of an encoder:
  Encoder: big spatial input  →  small feature vector  (compression)
  Decoder: small feature vector →  big spatial output  (generation)

Our decoder takes the fused feature vector (B, hidden_dim) and
generates a 256×256 RGB video frame.

How does it "grow" a vector back into an image?
  We use ConvTranspose2d (also called "upsampling convolution" or "deconvolution").
  Each ConvTranspose2d doubles the spatial resolution:
    1×1  →  8×8  →  16×16  →  64×64  →  128×128  →  256×256

Think of it like zooming in: we start with one "seed" pixel that encodes everything,
then gradually reveal more detail at each resolution level.
"""

import torch
import torch.nn as nn


class UpBlock(nn.Module):
    """
    A single upsampling step: 2× spatial resolution.
    ConvTranspose2d → BatchNorm → ReLU
    """
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(
                in_ch, out_ch,
                kernel_size=4, stride=2, padding=1,  # stride=2 → 2× upsampling
                bias=False
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class VideoDecoder(nn.Module):
    """
    Generates a 256×256 RGB video frame from a fused feature vector.

    Architecture:
      Input: (B, hidden_dim)
        ↓  Linear: expand to (B, 512 * 1 * 1)
        ↓  Reshape: (B, 512, 1, 1)
        ↓  UpBlock(512 → 256):  (B, 256, 2, 2)     — not visible yet
        ↓  UpBlock(256 → 256):  (B, 256, 4, 4)     — tiny 4×4 "thumbnail"
        ↓  UpBlock(256 → 128):  (B, 128, 8, 8)
        ↓  UpBlock(128 → 64):   (B, 64, 16, 16)
        ↓  UpBlock(64 → 32):    (B, 32, 32, 32)
        ↓  UpBlock(32 → 16):    (B, 16, 64, 64)
        ↓  UpBlock(16 → 8):     (B, 8, 128, 128)
        ↓  Final ConvTranspose: (B, 3, 256, 256)   — full-res RGB frame
        ↓  Tanh: output in [-1, 1]

    The channel count decreases while spatial size grows — a common decoder pattern.
    """

    def __init__(self, hidden_dim: int = 256):
        super().__init__()

        # Step 1: project the flat feature vector to a tiny 1×1 spatial seed
        self.fc = nn.Linear(hidden_dim, 512 * 1 * 1)

        # Step 2: progressively upsample to full resolution
        self.up_blocks = nn.Sequential(
            UpBlock(512, 256),   # 1×1   → 2×2
            UpBlock(256, 256),   # 2×2   → 4×4
            UpBlock(256, 128),   # 4×4   → 8×8
            UpBlock(128, 64),    # 8×8   → 16×16
            UpBlock(64,  32),    # 16×16 → 32×32
            UpBlock(32,  16),    # 32×32 → 64×64
            UpBlock(16,  8),     # 64×64 → 128×128
        )

        # Final layer: go to 256×256 with 3 output channels (RGB)
        self.final = nn.ConvTranspose2d(
            8, 3, kernel_size=4, stride=2, padding=1  # 128×128 → 256×256
        )

        # Tanh squashes output to [-1, 1] — matches our normalized RGB input
        self.tanh = nn.Tanh()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: fused feature vector (B, hidden_dim)
        Returns:
            frame: generated RGB frame (B, 3, 256, 256), range [-1, 1]
        """
        assert z.ndim == 2, (
            f"VideoDecoder expects (B, hidden_dim), got {tuple(z.shape)}"
        )

        x = self.fc(z)                    # (B, 512)
        x = x.view(x.shape[0], 512, 1, 1) # (B, 512, 1, 1)
        x = self.up_blocks(x)             # (B, 8, 128, 128)
        x = self.final(x)                 # (B, 3, 256, 256)
        return self.tanh(x)
