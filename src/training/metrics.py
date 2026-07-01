"""
Evaluation Metrics
──────────────────
Metrics measure HOW GOOD the generated video looks — different from the loss.
Loss is used DURING training to update weights.
Metrics are used AFTER training to EVALUATE quality.

Two standard metrics for image/video quality:

  1. PSNR (Peak Signal-to-Noise Ratio)
     → Measures pixel-level accuracy in dB (decibels)
     → Higher is better. 30 dB = good. 40 dB = excellent.
     → Problem: high PSNR doesn't always mean it looks good to humans.

  2. SSIM (Structural Similarity Index)
     → Measures perceived image quality: luminance + contrast + structure
     → Range: 0 to 1. Closer to 1 = better.
     → Better correlates with human perception than PSNR.

Both are reference-based metrics: they compare a generated image against a ground truth.
"""

import torch
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure


class VideoMetrics:
    """Wrapper for PSNR and SSIM metrics."""

    def __init__(self, device: str = "cpu"):
        self.psnr = PeakSignalNoiseRatio(data_range=2.0).to(device)  # range: [-1,1] → 2.0
        self.ssim = StructuralSimilarityIndexMeasure(data_range=2.0).to(device)
        self.device = device

    def compute(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> dict:
        """
        Args:
            pred:   generated frames  (B, 3, H, W), range [-1, 1]
            target: ground truth frames (B, 3, H, W), range [-1, 1]
        Returns:
            dict with 'psnr' and 'ssim' scalar values
        """
        pred   = pred.to(self.device)
        target = target.to(self.device)

        psnr_val = self.psnr(pred, target).item()
        ssim_val = self.ssim(pred, target).item()

        return {"psnr": psnr_val, "ssim": ssim_val}

    def reset(self):
        self.psnr.reset()
        self.ssim.reset()


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Standalone PSNR computation. Input range: [-1, 1]."""
    metric = PeakSignalNoiseRatio(data_range=2.0)
    return metric(pred.cpu(), target.cpu()).item()


def compute_ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Standalone SSIM computation. Input range: [-1, 1]."""
    metric = StructuralSimilarityIndexMeasure(data_range=2.0)
    return metric(pred.cpu(), target.cpu()).item()
