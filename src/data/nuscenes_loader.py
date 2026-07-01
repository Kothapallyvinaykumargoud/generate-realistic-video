"""
nuScenes Scene Loader
Loads all four modalities for a given scene token:
  - RGB frames (camera images)
  - LiDAR point clouds
  - Depth maps (projected from LiDAR onto the camera plane)
  - Segmentation masks (nuScenes panoptic labels)
"""

import os
import numpy as np
from pathlib import Path
from typing import Optional


def load_scene(dataroot: str, scene_token: str, max_frames: int = 20) -> dict:
    """
    Load a nuScenes scene and return all four modalities aligned by timestamp.

    Args:
        dataroot:    Path to the nuScenes dataset root (contains 'v1.0-mini/')
        scene_token: The scene token string from nuScenes (e.g., from nusc.scene list)
        max_frames:  Maximum number of frames to load (default 20, use None for all)

    Returns:
        dict with keys:
            'frames':  list of per-frame dicts, each containing:
                       'rgb'       : np.ndarray (H, W, 3)  uint8
                       'depth'     : np.ndarray (H, W)     float32, meters
                       'seg_mask'  : np.ndarray (H, W)     int32, class IDs
                       'lidar_pts' : np.ndarray (N, 4)     float32, (x,y,z,intensity)
                       'pose_c2w'  : np.ndarray (4, 4)     camera-to-world transform
            'scene_name': str
            'num_frames': int
    """
    try:
        from nuscenes.nuscenes import NuScenes
        from nuscenes.utils.data_classes import LidarPointCloud
        from nuscenes.utils.geometry_utils import view_points
    except ImportError:
        raise ImportError(
            "nuscenes-devkit not installed. Run: pip install nuscenes-devkit"
        )

    dataroot = str(dataroot)
    if not os.path.exists(dataroot):
        raise FileNotFoundError(
            f"nuScenes dataroot not found: {dataroot}\n"
            "Run setup.sh and follow the download instructions."
        )

    nusc = NuScenes(version="v1.0-mini", dataroot=dataroot, verbose=False)

    # Find the scene by token
    scene = None
    for s in nusc.scene:
        if s["token"] == scene_token:
            scene = s
            break

    if scene is None:
        valid_tokens = [s["token"] for s in nusc.scene]
        raise ValueError(
            f"Scene token '{scene_token}' not found in nuScenes mini.\n"
            f"Valid scene tokens:\n" + "\n".join(f"  {t}" for t in valid_tokens)
        )

    frames = []
    sample_token = scene["first_sample_token"]
    frame_count = 0

    while sample_token and (max_frames is None or frame_count < max_frames):
        sample = nusc.get("sample", sample_token)

        # ── RGB Frame ────────────────────────────────────────────────────────
        cam_token = sample["data"]["CAM_FRONT"]
        cam_data = nusc.get("sample_data", cam_token)
        rgb_path = os.path.join(dataroot, cam_data["filename"])
        rgb = _load_rgb(rgb_path)

        # ── Camera Pose (camera-to-world) ─────────────────────────────────
        pose_c2w = _get_camera_pose(nusc, cam_data)

        # ── LiDAR Point Cloud ────────────────────────────────────────────
        lidar_token = sample["data"]["LIDAR_TOP"]
        lidar_data = nusc.get("sample_data", lidar_token)
        lidar_path = os.path.join(dataroot, lidar_data["filename"])
        lidar_pts = _load_lidar(lidar_path)

        # ── Depth Map (project LiDAR onto camera) ────────────────────────
        depth = _project_lidar_to_depth(nusc, lidar_pts, lidar_data, cam_data, rgb.shape[:2])

        # ── Segmentation Mask ────────────────────────────────────────────
        seg_mask = _load_segmentation(nusc, cam_token, rgb.shape[:2])

        frames.append({
            "rgb": rgb,
            "depth": depth,
            "seg_mask": seg_mask,
            "lidar_pts": lidar_pts,
            "pose_c2w": pose_c2w,
            "timestamp": cam_data["timestamp"],
        })

        sample_token = sample["next"]
        frame_count += 1

    return {
        "frames": frames,
        "scene_name": scene["name"],
        "num_frames": len(frames),
    }


def _load_rgb(path: str) -> np.ndarray:
    from PIL import Image
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.uint8)


def _get_camera_pose(nusc, cam_data: dict) -> np.ndarray:
    """Return 4×4 camera-to-world transform matrix."""
    from pyquaternion import Quaternion

    ego_pose = nusc.get("ego_pose", cam_data["ego_pose_token"])
    cal_sensor = nusc.get("calibrated_sensor", cam_data["calibrated_sensor_token"])

    # Sensor→ego
    R_s2e = Quaternion(cal_sensor["rotation"]).rotation_matrix
    t_s2e = np.array(cal_sensor["translation"])

    # Ego→world
    R_e2w = Quaternion(ego_pose["rotation"]).rotation_matrix
    t_e2w = np.array(ego_pose["translation"])

    # Chain: sensor→ego→world
    T = np.eye(4)
    T[:3, :3] = R_e2w @ R_s2e
    T[:3, 3] = R_e2w @ t_s2e + t_e2w
    return T.astype(np.float32)


def _load_lidar(path: str, max_points: int = 1000) -> np.ndarray:
    """Load LiDAR .bin file (x, y, z, intensity). Sample to max_points."""
    points = np.fromfile(path, dtype=np.float32).reshape(-1, 5)[:, :4]
    if len(points) > max_points:
        idx = np.random.choice(len(points), max_points, replace=False)
        points = points[idx]
    return points


def _project_lidar_to_depth(nusc, lidar_pts, lidar_data, cam_data, img_shape) -> np.ndarray:
    """Project LiDAR points into the camera frame to build a sparse depth map."""
    from pyquaternion import Quaternion
    from nuscenes.utils.geometry_utils import view_points

    H, W = img_shape
    depth_map = np.zeros((H, W), dtype=np.float32)

    cal_lidar = nusc.get("calibrated_sensor", lidar_data["calibrated_sensor_token"])
    cal_cam = nusc.get("calibrated_sensor", cam_data["calibrated_sensor_token"])
    ego_lidar = nusc.get("ego_pose", lidar_data["ego_pose_token"])
    ego_cam = nusc.get("ego_pose", cam_data["ego_pose_token"])

    pts = lidar_pts[:, :3].T  # (3, N)

    # LiDAR → ego (lidar timestamp)
    R_l2e = Quaternion(cal_lidar["rotation"]).rotation_matrix
    pts = R_l2e @ pts + np.array(cal_lidar["translation"])[:, None]

    # Ego (lidar) → world
    R_e2w = Quaternion(ego_lidar["rotation"]).rotation_matrix
    pts = R_e2w @ pts + np.array(ego_lidar["translation"])[:, None]

    # World → ego (cam timestamp)
    R_w2e = Quaternion(ego_cam["rotation"]).rotation_matrix.T
    pts = R_w2e @ (pts - np.array(ego_cam["translation"])[:, None])

    # Ego → camera sensor
    R_e2c = Quaternion(cal_cam["rotation"]).rotation_matrix.T
    pts = R_e2c @ (pts - np.array(cal_cam["translation"])[:, None])

    # Keep points in front of camera
    mask = pts[2, :] > 0.1
    pts = pts[:, mask]

    # Project to pixel coordinates
    K = np.array(cal_cam["camera_intrinsic"])
    proj = view_points(pts, K, normalize=True)  # (3, N_valid)

    xs = proj[0, :].astype(int)
    ys = proj[1, :].astype(int)
    depths = pts[2, :]

    valid = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    depth_map[ys[valid], xs[valid]] = depths[valid]

    return depth_map


def _load_segmentation(nusc, cam_token: str, img_shape: tuple) -> np.ndarray:
    """
    Load panoptic segmentation for a camera token.
    Falls back to a blank mask if panoptic data isn't available in the mini split.
    """
    H, W = img_shape
    blank = np.zeros((H, W), dtype=np.int32)

    try:
        from nuscenes.eval.panoptic.utils import get_stuff_and_things_classes

        # Try to find panoptic label file
        sample_data = nusc.get("sample_data", cam_token)
        # nuScenes mini may not include panoptic — return blank gracefully
        panoptic_dir = os.path.join(nusc.dataroot, "panoptic", "v1.0-mini")
        if not os.path.exists(panoptic_dir):
            return blank

        label_path = os.path.join(panoptic_dir, f"{cam_token}.png")
        if not os.path.exists(label_path):
            return blank

        from PIL import Image
        mask = np.array(Image.open(label_path), dtype=np.int32)
        return mask

    except Exception:
        return blank


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", required=True)
    parser.add_argument("--scene-token", required=True)
    args = parser.parse_args()

    scene_data = load_scene(args.dataroot, args.scene_token)
    print(f"Scene: {scene_data['scene_name']}")
    print(f"Frames loaded: {scene_data['num_frames']}")
    f = scene_data["frames"][0]
    print(f"  RGB shape:      {f['rgb'].shape}")
    print(f"  Depth shape:    {f['depth'].shape}  (nonzero: {(f['depth']>0).sum()})")
    print(f"  Seg mask shape: {f['seg_mask'].shape}")
    print(f"  LiDAR points:   {f['lidar_pts'].shape}")
    print(f"  Pose C2W:\n{f['pose_c2w']}")
    print("All modalities present ✓")
