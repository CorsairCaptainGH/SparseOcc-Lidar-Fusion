"""
LiDAR Data Loading for SparseOcc-Lidar nuScenes Dataset.

Loads LiDAR point clouds from nuScenes dataset and prepares them
for the SparseOcc-Lidar model.
"""

import os
import numpy as np
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import transform_matrix
from pyquaternion import Quaternion


def load_lidar_points(lidar_path: str,
                      lidar2ego_translation: np.ndarray = None,
                      lidar2ego_rotation: np.ndarray = None,
                      ego2global_translation: np.ndarray = None,
                      ego2global_rotation: np.ndarray = None,
                      min_distance: float = 0.5,
                      max_distance: float = 50.0,
                      num_features: int = 5) -> np.ndarray:
    """
    Load and preprocess a single LiDAR point cloud.

    Args:
        lidar_path: Path to the .pcd.bin file.
        lidar2ego_translation: LiDAR to ego translation (3,).
        lidar2ego_rotation: LiDAR to ego rotation (4,) quaternion.
        ego2global_translation: Ego to global translation (3,).
        ego2global_rotation: Ego to global rotation (3,3).
        min_distance: Minimum point distance (m).
        max_distance: Maximum point distance (m).
        num_features: Number of output features (default 5: x, y, z, intensity, time_lag).

    Returns:
        points: [N, num_features] numpy array of LiDAR points.
    """
    # Load point cloud
    pc = LidarPointCloud.from_file(lidar_path)

    # Get xyz and intensity
    points = pc.points.T  # [N, 4] -> x, y, z, intensity

    # Filter by distance
    distances = np.sqrt(np.sum(points[:, :3] ** 2, axis=1))
    mask = (distances >= min_distance) & (distances <= max_distance)
    points = points[mask]

    if points.shape[0] == 0:
        return np.zeros((0, num_features), dtype=np.float32)

    # Transform to ego frame if transforms provided
    if lidar2ego_translation is not None and lidar2ego_rotation is not None:
        # LiDAR -> ego
        lidar2ego = transform_matrix(
            lidar2ego_translation,
            Quaternion(lidar2ego_rotation),
            inverse=False
        )
        points_ego = points[:, :3].copy()
        points_ego = np.concatenate(
            [points_ego, np.ones((points_ego.shape[0], 1))], axis=1
        )
        points_ego = points_ego @ lidar2ego.T
        points[:, :3] = points_ego[:, :3]

    # Build output features
    out_features = np.zeros((points.shape[0], num_features), dtype=np.float32)
    out_features[:, :3] = points[:, :3]  # x, y, z
    out_features[:, 3] = points[:, 3] if points.shape[1] > 3 else 0  # intensity

    # Time lag (0 for keyframe, or computed from sweeps)
    if num_features > 4:
        out_features[:, 4] = 0.0  # time_lag = 0 for keyframe

    return out_features


def load_lidar_sweeps(sweeps_info: list,
                      lidar2ego_translation: np.ndarray,
                      lidar2ego_rotation: np.ndarray,
                      ego2global_translation: np.ndarray,
                      ego2global_rotation: np.ndarray,
                      data_root: str = 'data/nuscenes/',
                      num_sweeps: int = 10,
                      time_interval: float = 0.05) -> list:
    """
    Load LiDAR sweeps for temporal context.

    Args:
        sweeps_info: List of sweep info dicts.
        lidar2ego_translation: LiDAR to ego translation.
        lidar2ego_rotation: LiDAR to ego rotation.
        ego2global_translation: Ego to global translation.
        ego2global_rotation: Ego to global rotation.
        data_root: nuScenes data root.
        num_sweeps: Max number of sweeps to load.
        time_interval: Time interval between sweeps (s).

    Returns:
        all_points: List of [N_i, 5] numpy arrays per sweep.
    """
    all_points = []

    for i, sweep in enumerate(sweeps_info[:num_sweeps]):
        if 'lidar_path' in sweep:
            lidar_path = os.path.join(data_root, sweep['lidar_path'])
        elif 'LIDAR_TOP' in sweep:
            lidar_path = os.path.join(data_root, sweep['LIDAR_TOP'])
        else:
            continue

        if not os.path.exists(lidar_path):
            continue

        # Load points
        points = load_lidar_points(
            lidar_path,
            lidar2ego_translation=sweep.get('lidar2ego_translation', lidar2ego_translation),
            lidar2ego_rotation=sweep.get('lidar2ego_rotation', lidar2ego_rotation),
            ego2global_translation=ego2global_translation,
            ego2global_rotation=ego2global_rotation,
            num_features=5,
        )

        # Set time lag
        if points.shape[0] > 0:
            points[:, 4] = i * time_interval

        all_points.append(points)

    return all_points


def collate_lidar_points(lidar_points_list: list) -> list:
    """
    Collate LiDAR point clouds from a batch into tensors.

    Args:
        lidar_points_list: List of lists of [N_i, 5] numpy arrays.
                          Each outer element is one batch item containing
                          multiple sweeps.

    Returns:
        List of [N_total, 5] tensors, one per batch item.
    """
    import torch

    collated = []
    for sweeps in lidar_points_list:
        if isinstance(sweeps, list):
            # Concatenate all sweeps
            valid = [s for s in sweeps if s.shape[0] > 0]
            if len(valid) > 0:
                concat = np.concatenate(valid, axis=0)
            else:
                concat = np.zeros((1, 5), dtype=np.float32)
        else:
            concat = sweeps if sweeps.shape[0] > 0 else np.zeros((1, 5), dtype=np.float32)

        collated.append(torch.from_numpy(concat).float())

    return collated
