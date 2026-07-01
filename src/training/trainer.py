"""
Training Loop
─────────────
This is the core training loop — the "heartbeat" of learning.
Every deep learning model trains by repeating this cycle:

  For each batch of data:
    1. FORWARD PASS   → model makes a prediction (forward())
    2. COMPUTE LOSS   → measure how wrong the prediction is
    3. BACKWARD PASS  → compute gradients (loss.backward())
                        gradient = "which direction does each weight need to move?"
    4. OPTIMIZER STEP → update weights in the gradient direction (optimizer.step())
    5. REPEAT

This is gradient descent. Over many iterations, the model gets better.

Key concepts you'll see here:
  - optimizer.zero_grad(): clear old gradients before each new backward pass
  - loss.backward():        compute gradients via backpropagation
  - optimizer.step():       apply the gradient update
  - model.train() / eval(): tell PyTorch whether we're training or evaluating
                             (affects dropout and batchnorm behavior)
  - torch.no_grad():        disable gradient tracking during evaluation (saves memory)
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Optional
from tqdm import tqdm

from .losses import CombinedLoss
from .metrics import VideoMetrics


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-4,
        perceptual_weight: float = 0.1,
        checkpoint_dir: str = "./outputs/checkpoints",
        device: Optional[str] = None,
    ):
        self.model = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)

        # Optimizer: Adam is the standard choice for deep learning
        # Adam adapts the learning rate per parameter — more robust than plain SGD
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        # Learning rate scheduler: reduce LR when loss plateaus
        # This is a common trick to squeeze more performance after initial convergence
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=3, verbose=True
        )

        self.loss_fn = CombinedLoss(perceptual_weight=perceptual_weight).to(self.device)
        self.metrics = VideoMetrics(device=self.device)

        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

        self.history = {"train_loss": [], "val_loss": [], "psnr": [], "ssim": []}

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 10,
        checkpoint_every: int = 5,
    ) -> dict:
        """
        Full training run.

        Args:
            train_loader:    DataLoader for training data
            val_loader:      DataLoader for validation (optional)
            epochs:          number of complete passes through the training data
            checkpoint_every: save a model checkpoint every N epochs

        Returns:
            self.history — dict of loss/metric lists for plotting
        """
        print(f"\nTraining on device: {self.device}")
        print(f"Model parameters: {self.model.count_parameters():,}")
        print(f"Epochs: {epochs}  |  Batches/epoch: {len(train_loader)}\n")

        for epoch in range(1, epochs + 1):
            # ── Training Phase ────────────────────────────────────────────
            self.model.train()  # enable dropout, batchnorm in training mode
            train_loss = self._run_epoch(train_loader, is_train=True, epoch=epoch)

            # ── Validation Phase ──────────────────────────────────────────
            val_loss = None
            if val_loader is not None:
                self.model.eval()  # disable dropout, use running stats for batchnorm
                with torch.no_grad():  # no gradient tracking needed for evaluation
                    val_loss, psnr, ssim = self._run_eval(val_loader)

                print(
                    f"Epoch {epoch:3d}/{epochs} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"PSNR: {psnr:.2f} dB | "
                    f"SSIM: {ssim:.4f}"
                )

                self.history["val_loss"].append(val_loss)
                self.history["psnr"].append(psnr)
                self.history["ssim"].append(ssim)
                self.scheduler.step(val_loss)
            else:
                print(f"Epoch {epoch:3d}/{epochs} | Train Loss: {train_loss:.4f}")
                self.scheduler.step(train_loss)

            self.history["train_loss"].append(train_loss)

            # ── Checkpoint ────────────────────────────────────────────────
            if epoch % checkpoint_every == 0:
                self._save_checkpoint(epoch)

        print("\nTraining complete!")
        return self.history

    def _run_epoch(self, loader: DataLoader, is_train: bool, epoch: int) -> float:
        total_loss = 0.0

        for batch in tqdm(loader, desc=f"Epoch {epoch}", leave=False):
            rgb, depth, seg, lidar, target = [b.to(self.device) for b in batch]

            if is_train:
                self.optimizer.zero_grad()  # CRITICAL: clear gradients from previous batch

            output = self.model(rgb, depth, seg, lidar)
            pred_frame = output["frame"]

            loss_dict = self.loss_fn(pred_frame, target)
            loss = loss_dict["total"]

            if is_train:
                loss.backward()  # compute gradients
                # Gradient clipping: prevents exploding gradients (common issue in deep nets)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()  # update weights

            total_loss += loss.item()

        return total_loss / len(loader)

    def _run_eval(self, loader: DataLoader) -> tuple:
        total_loss = 0.0
        all_preds, all_targets = [], []

        for batch in loader:
            rgb, depth, seg, lidar, target = [b.to(self.device) for b in batch]
            output = self.model(rgb, depth, seg, lidar)
            pred_frame = output["frame"]

            loss_dict = self.loss_fn(pred_frame, target)
            total_loss += loss_dict["total"].item()

            all_preds.append(pred_frame.cpu())
            all_targets.append(target.cpu())

        preds   = torch.cat(all_preds,   dim=0)
        targets = torch.cat(all_targets, dim=0)
        m = self.metrics.compute(preds, targets)

        return total_loss / len(loader), m["psnr"], m["ssim"]

    def _save_checkpoint(self, epoch: int):
        path = os.path.join(self.checkpoint_dir, f"checkpoint_epoch_{epoch:03d}.pt")
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": self.history,
        }, path)
        print(f"  ✓ Checkpoint saved: {path}")

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.history = ckpt.get("history", self.history)
        print(f"Loaded checkpoint from epoch {ckpt['epoch']}")
        return ckpt["epoch"]
