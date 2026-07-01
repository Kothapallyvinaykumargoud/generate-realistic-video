"""
Visualization Utilities
Used by all notebooks to display modalities, training curves, and results.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Optional


# nuScenes-compatible class color palette (19 classes)
SEG_COLORS = [
    [128, 64, 128],  # 0  road
    [244, 35, 232],  # 1  sidewalk
    [70, 70, 70],    # 2  building
    [102, 102, 156], # 3  wall
    [190, 153, 153], # 4  fence
    [153, 153, 153], # 5  pole
    [250, 170, 30],  # 6  traffic light
    [220, 220, 0],   # 7  traffic sign
    [107, 142, 35],  # 8  vegetation
    [152, 251, 152], # 9  terrain
    [70, 130, 180],  # 10 sky
    [220, 20, 60],   # 11 person
    [255, 0, 0],     # 12 rider
    [0, 0, 142],     # 13 car
    [0, 0, 70],      # 14 truck
    [0, 60, 100],    # 15 bus
    [0, 80, 100],    # 16 train
    [0, 0, 230],     # 17 motorcycle
    [119, 11, 32],   # 18 bicycle
]

SEG_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic light", "traffic sign", "vegetation", "terrain", "sky",
    "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle",
]


def show_modalities(frame: dict, title: str = "Scene Modalities", save_path: Optional[str] = None):
    """
    Display all four modalities for a single frame side by side.

    Args:
        frame: dict with keys 'rgb', 'depth', 'seg_mask', 'lidar_pts'
               (raw numpy arrays from nuscenes_loader)
        title: overall figure title
        save_path: if provided, save the figure to this path
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # ── RGB Image ──────────────────────────────────────────────────────────
    axes[0].imshow(frame["rgb"])
    axes[0].set_title("RGB Camera\n(visual appearance)")
    axes[0].axis("off")

    # ── Depth Map ──────────────────────────────────────────────────────────
    depth = frame["depth"]
    # Replace zeros (missing) with NaN for cleaner visualization
    depth_vis = depth.copy()
    depth_vis[depth_vis == 0] = np.nan
    im = axes[1].imshow(depth_vis, cmap="plasma")
    axes[1].set_title("Depth Map\n(distance in meters)")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="meters")

    # ── Segmentation Mask ──────────────────────────────────────────────────
    seg = frame["seg_mask"]
    color_mask = np.zeros((*seg.shape, 3), dtype=np.uint8)
    for class_id, color in enumerate(SEG_COLORS):
        color_mask[seg == class_id] = color
    axes[2].imshow(color_mask)
    axes[2].set_title("Segmentation Mask\n(object classes)")
    axes[2].axis("off")
    # Add a small legend for the classes present
    present_classes = np.unique(seg)
    patches = [
        mpatches.Patch(color=np.array(SEG_COLORS[c]) / 255.0, label=SEG_NAMES[c])
        for c in present_classes if c < len(SEG_NAMES)
    ][:6]  # limit to 6 for space
    axes[2].legend(handles=patches, loc="lower right", fontsize=6, framealpha=0.8)

    # ── LiDAR Point Cloud (top-down / bird's-eye view) ────────────────────
    lidar = frame["lidar_pts"]
    x, y, z = lidar[:, 0], lidar[:, 1], lidar[:, 2]
    intensity = lidar[:, 3]
    axes[3].scatter(x, y, c=intensity, cmap="viridis", s=1, alpha=0.6)
    axes[3].set_title("LiDAR Point Cloud\n(top-down view, colored by intensity)")
    axes[3].set_xlabel("x (m)")
    axes[3].set_ylabel("y (m)")
    axes[3].set_aspect("equal")
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_path}")
    plt.show()


def plot_loss_curve(history: dict, save_path: Optional[str] = None):
    """
    Plot training and validation loss curves.

    Args:
        history: dict from Trainer.train() — keys: 'train_loss', 'val_loss', 'psnr', 'ssim'
    """
    has_val = len(history.get("val_loss", [])) > 0
    n_plots = 3 if has_val else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss curve
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="steelblue", marker="o")
    if has_val:
        axes[0].plot(epochs, history["val_loss"], label="Val Loss", color="coral", marker="o")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curve")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    if has_val:
        # PSNR
        axes[1].plot(epochs, history["psnr"], color="mediumseagreen", marker="o")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("PSNR (dB)")
        axes[1].set_title("PSNR (higher = better)")
        axes[1].grid(True, alpha=0.3)

        # SSIM
        axes[2].plot(epochs, history["ssim"], color="mediumpurple", marker="o")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("SSIM")
        axes[2].set_title("SSIM (higher = better, max 1.0)")
        axes[2].grid(True, alpha=0.3)

    plt.suptitle("Training Progress", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_path}")
    plt.show()


def show_attention_weights(attn_weights: torch.Tensor, modality_names: list = None, save_path: Optional[str] = None):
    """
    Visualize cross-attention weight matrix.
    Shows how much each modality attended to every other modality.

    Args:
        attn_weights: (B, M, M) tensor from CrossAttentionFusion
        modality_names: labels for rows/columns (default: RGB, Depth, Seg, LiDAR)
    """
    if modality_names is None:
        modality_names = ["RGB", "Depth", "Segmentation", "LiDAR"]

    # Average over batch
    weights = attn_weights.detach().cpu().float().mean(0).numpy()  # (M, M)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(weights, cmap="Blues", vmin=0, vmax=weights.max())
    ax.set_xticks(range(len(modality_names)))
    ax.set_yticks(range(len(modality_names)))
    ax.set_xticklabels(modality_names, rotation=30, ha="right")
    ax.set_yticklabels(modality_names)
    ax.set_xlabel("Key (attended to)")
    ax.set_ylabel("Query (attending)")
    ax.set_title("Cross-Attention Weights\n(row = query, col = key)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Annotate cells
    for i in range(len(modality_names)):
        for j in range(len(modality_names)):
            ax.text(j, i, f"{weights[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="black" if weights[i, j] < weights.max() * 0.6 else "white")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def save_video(frames: list, output_path: str, fps: int = 10):
    """
    Save a list of numpy RGB frames as an MP4 video.

    Args:
        frames:      list of (H, W, 3) uint8 numpy arrays
        output_path: path to output .mp4 file
        fps:         frames per second
    """
    try:
        import imageio
    except ImportError:
        raise ImportError("Run: pip install imageio imageio-ffmpeg")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(output_path, frames, fps=fps, quality=8)
    print(f"Video saved: {output_path}  ({len(frames)} frames at {fps} fps)")


def tensor_to_rgb(tensor: torch.Tensor) -> np.ndarray:
    """Convert a (3, H, W) float tensor in [-1,1] to a (H,W,3) uint8 numpy array."""
    t = tensor.detach().cpu().float()
    t = (t.clamp(-1, 1) + 1) / 2 * 255
    return t.permute(1, 2, 0).numpy().astype(np.uint8)
