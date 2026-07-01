"""
Data Transforms
Preprocessing pipeline that converts raw nuScenes modalities into
normalized tensors ready for the model.

What happens here:
  - RGB:          resize → normalize to [-1, 1]
  - Depth:        resize → clip to valid range → normalize to [0, 1]
  - Segmentation: resize (nearest) → one-hot encode
  - LiDAR:        sample N points → voxelize to a 3D occupancy grid → normalize
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def preprocess_frame(
    rgb: np.ndarray,
    depth: np.ndarray,
    seg: np.ndarray,
    lidar: np.ndarray,
    image_size: int = 256,
    num_seg_classes: int = 19,
    lidar_max_points: int = 1000,
    depth_min: float = 0.1,
    depth_max: float = 80.0,
) -> dict:
    """
    Convert one frame's raw numpy arrays into normalized torch tensors.

    Args:
        rgb:             (H, W, 3) uint8
        depth:           (H, W)    float32, meters (0 = missing)
        seg:             (H, W)    int32, class IDs
        lidar:           (N, 4)    float32, (x, y, z, intensity)
        image_size:      target H and W for spatial modalities
        num_seg_classes: number of semantic classes for one-hot encoding
        lidar_max_points: number of points to keep (random sample)
        depth_min/max:   valid depth range in meters

    Returns:
        dict with tensors:
            'rgb':    (3, H, W)              float32, range [-1, 1]
            'depth':  (1, H, W)              float32, range [0, 1]
            'seg':    (num_seg_classes, H, W) float32, one-hot
            'lidar':  (lidar_max_points, 4)  float32, normalized
    """
    return {
        "rgb":   _preprocess_rgb(rgb, image_size),
        "depth": _preprocess_depth(depth, image_size, depth_min, depth_max),
        "seg":   _preprocess_seg(seg, image_size, num_seg_classes),
        "lidar": _preprocess_lidar(lidar, lidar_max_points),
    }


def _preprocess_rgb(rgb: np.ndarray, size: int) -> torch.Tensor:
    img = Image.fromarray(rgb).resize((size, size), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0  # [0, 1]
    arr = arr * 2.0 - 1.0                           # [-1, 1]
    return torch.from_numpy(arr.transpose(2, 0, 1)) # (3, H, W)


def _preprocess_depth(
    depth: np.ndarray, size: int, d_min: float, d_max: float
) -> torch.Tensor:
    t = torch.from_numpy(depth).unsqueeze(0).unsqueeze(0).float()  # (1, 1, H, W)
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    t = t.squeeze(0)                                                 # (1, H, W)

    # Normalize valid depth to [0, 1]; zero stays zero (missing)
    valid = t > 0
    t[valid] = (t[valid].clamp(d_min, d_max) - d_min) / (d_max - d_min)
    return t


def _preprocess_seg(seg: np.ndarray, size: int, num_classes: int) -> torch.Tensor:
    img = Image.fromarray(seg.astype(np.uint8)).resize((size, size), Image.NEAREST)
    arr = np.array(img, dtype=np.int64)
    arr = arr.clip(0, num_classes - 1)

    t = torch.from_numpy(arr)                              # (H, W)
    one_hot = F.one_hot(t, num_classes=num_classes)        # (H, W, C)
    return one_hot.permute(2, 0, 1).float()                # (C, H, W)


def _preprocess_lidar(lidar: np.ndarray, max_points: int) -> torch.Tensor:
    pts = lidar[:, :4].copy()  # (N, 4)  x, y, z, intensity

    # Sample or pad to exactly max_points
    N = len(pts)
    if N >= max_points:
        idx = np.random.choice(N, max_points, replace=False)
        pts = pts[idx]
    else:
        # Pad with zeros if fewer points than expected
        pad = np.zeros((max_points - N, 4), dtype=np.float32)
        pts = np.vstack([pts, pad])

    # Normalize each column to [-1, 1] using fixed scene bounds
    # x, y: ±50 m (typical driving scene)  z: ±5 m  intensity: 0-255
    bounds = np.array([50.0, 50.0, 5.0, 255.0], dtype=np.float32)
    mins   = np.array([-50.0, -50.0, -5.0, 0.0], dtype=np.float32)
    pts = (pts - mins) / (2 * bounds)  # [0, 1]
    pts = pts * 2.0 - 1.0             # [-1, 1]
    pts = pts.clip(-1.0, 1.0)

    return torch.from_numpy(pts.astype(np.float32))  # (max_points, 4)
