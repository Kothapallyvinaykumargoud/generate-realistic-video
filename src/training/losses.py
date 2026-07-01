"""
Loss Functions
──────────────
A loss function measures HOW WRONG the model's prediction is.
The training loop uses this signal to update the model's weights.

We use two losses combined:

  1. L1 Reconstruction Loss
     → Measures pixel-by-pixel difference: |predicted - target|
     → Simple, but blurry results (model averages uncertainty)

  2. Perceptual Loss
     → Compares high-level features extracted by a pretrained VGG network
     → Captures textures, edges, and structures that L1 misses
     → Produces sharper, more realistic images

  Total loss = L1 + perceptual_weight × Perceptual
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ReconstructionLoss(nn.Module):
    """L1 pixel loss — simple and fast."""

    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred:   generated frame  (B, 3, H, W)
            target: ground truth frame (B, 3, H, W)
        Returns:
            scalar loss value
        """
        return self.l1(pred, target)


class PerceptualLoss(nn.Module):
    """
    VGG-based perceptual loss.

    How it works:
      1. Pass both pred and target through a pretrained VGG16 network
      2. Extract intermediate feature maps (not the final classification output)
      3. Compare the FEATURES — not the raw pixels
      4. If the features are similar → the images look perceptually similar to a human

    The VGG weights are FROZEN — we are not training VGG, just using it as a
    fixed "feature extractor" / "perceptual judge".
    """

    def __init__(self, layers: list = None):
        super().__init__()

        # Load pretrained VGG16 (downloads ~500 MB weights once)
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)

        # We only need the feature extractor part (not the classifier head)
        features = list(vgg.features.children())

        # Which VGG layers to use for perceptual comparison
        # Layer indices correspond to: relu1_2, relu2_2, relu3_3
        # Earlier layers = fine textures, later layers = high-level structures
        if layers is None:
            layers = [4, 9, 16]

        self.slices = nn.ModuleList([
            nn.Sequential(*features[:layers[0]+1]),
            nn.Sequential(*features[layers[0]+1:layers[1]+1]),
            nn.Sequential(*features[layers[1]+1:layers[2]+1]),
        ])

        # Freeze VGG — we are never updating these weights
        for param in self.parameters():
            param.requires_grad = False

        self.l1 = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        x, y = pred, target

        for slice_net in self.slices:
            x = slice_net(x)
            y = slice_net(y)
            loss = loss + self.l1(x, y)

        return loss


class CombinedLoss(nn.Module):
    """
    Reconstruction loss + perceptual loss.
    Total = L1 + perceptual_weight × Perceptual
    """

    def __init__(self, perceptual_weight: float = 0.1):
        super().__init__()
        self.recon = ReconstructionLoss()
        self.perceptual = PerceptualLoss()
        self.perceptual_weight = perceptual_weight

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> dict:
        """
        Returns:
            dict with 'total', 'l1', 'perceptual' — so we can log each separately
        """
        l1 = self.recon(pred, target)
        perc = self.perceptual(pred, target)
        total = l1 + self.perceptual_weight * perc

        return {"total": total, "l1": l1, "perceptual": perc}
