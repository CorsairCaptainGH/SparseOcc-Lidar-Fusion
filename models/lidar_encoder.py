"""
LiDAR Voxelization and Feature Encoding for SparseOcc-Lidar.

Reference: BEVFusion (Liu et al., 2023) - "BEVFusion: Multi-Task Multi-Sensor
Fusion with Unified Bird's-Eye View Representation"

This module converts raw LiDAR point clouds into voxel features aligned with
the camera occupancy grid. The approach follows BEVFusion's LiDAR branch:
  1. Dynamic voxelization of point cloud
  2. Per-voxel feature encoding (mean pooling of point features)
  3. Sparse 3D convolution (lightweight VoxelNet-style)
  4. Dense voxel feature output

Unlike BEVFusion which compresses Z to get BEV features, this module keeps
the full 3D voxel representation for voxel-level fusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DynamicVoxelizer(nn.Module):
    """
    Dynamic voxelization of LiDAR point cloud.

    Converts variable-length point clouds into fixed-size voxel grids.
    Unlike hard voxelization (which samples a fixed number of points per voxel),
    dynamic voxelization aggregates ALL points in each voxel.

    Args:
        pc_range: [x_min, y_min, z_min, x_max, y_max, z_max] in meters.
        voxel_dims: [nx, ny, nz] voxel grid dimensions.
        max_points_per_voxel: Max points to sample per voxel (for memory).
    """

    def __init__(
        self,
        pc_range: list = None,
        voxel_dims: list = None,
        max_points_per_voxel: int = 32,
    ):
        super().__init__()
        self.pc_range = pc_range or [-40, -40, -1.0, 40, 40, 5.4]
        self.voxel_dims = voxel_dims or [200, 200, 16]

        self.voxel_size = [
            (self.pc_range[3] - self.pc_range[0]) / self.voxel_dims[0],
            (self.pc_range[4] - self.pc_range[1]) / self.voxel_dims[1],
            (self.pc_range[5] - self.pc_range[2]) / self.voxel_dims[2],
        ]  # [0.4, 0.4, 0.4]
        self.max_points_per_voxel = max_points_per_voxel

    def forward(
        self, points: list
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Voxelize point clouds.

        Args:
            points: List of [N_i, C] point clouds, where C >= 3 (xyz + features).

        Returns:
            voxel_features: [B, nx, ny, nz, C] dense voxel features.
            voxel_coords: [B, N_voxels, 3] coordinates of non-empty voxels.
            voxel_mask: [B, nx, ny, nz] boolean mask of non-empty voxels.
        """
        B = len(points)
        nx, ny, nz = self.voxel_dims
        device = points[0].device

        voxel_features_batch = []
        voxel_coords_batch = []
        voxel_mask_batch = []

        for b in range(B):
            pts = points[b]  # [N, C]

            # Get xyz coordinates
            xyz = pts[:, :3]

            # Compute voxel indices
            vx = ((xyz[:, 0] - self.pc_range[0]) / self.voxel_size[0]).long()
            vy = ((xyz[:, 1] - self.pc_range[1]) / self.voxel_size[1]).long()
            vz = ((xyz[:, 2] - self.pc_range[2]) / self.voxel_size[2]).long()

            # Filter valid indices
            valid = (vx >= 0) & (vx < nx) & (vy >= 0) & (vy < ny) & (vz >= 0) & (vz < nz)
            vx, vy, vz = vx[valid], vy[valid], vz[valid]
            pts_valid = pts[valid]

            if vx.numel() == 0:
                # Empty point cloud
                voxel_feat = torch.zeros(nx, ny, nz, pts.shape[-1], device=device)
                voxel_coord = torch.zeros(0, 3, dtype=torch.long, device=device)
                voxel_mask = torch.zeros(nx, ny, nz, dtype=torch.bool, device=device)
            else:
                # Aggregate per voxel using scatter mean
                indices = vx * (ny * nz) + vy * nz + vz  # linearized index
                unique_idx, inverse_idx, counts = torch.unique(
                    indices, return_inverse=True, return_counts=True
                )

                # Per-voxel mean features
                voxel_feat = torch.zeros(nx * ny * nz, pts.shape[-1], device=device)
                voxel_feat.index_add_(0, inverse_idx, pts_valid)
                voxel_feat = voxel_feat[unique_idx]
                voxel_feat = voxel_feat / counts.float().unsqueeze(-1)

                # Create dense voxel feature map
                dense_feat = torch.zeros(nx, ny, nz, pts.shape[-1], device=device)
                vz_unique = unique_idx % nz
                vy_unique = (unique_idx // nz) % ny
                vx_unique = unique_idx // (ny * nz)
                dense_feat[vx_unique, vy_unique, vz_unique] = voxel_feat

                voxel_mask = torch.zeros(nx, ny, nz, dtype=torch.bool, device=device)
                voxel_mask[vx_unique, vy_unique, vz_unique] = True

                voxel_coord = torch.stack([vx_unique, vy_unique, vz_unique], dim=-1)

            voxel_features_batch.append(dense_feat)
            voxel_coords_batch.append(voxel_coord)
            voxel_mask_batch.append(voxel_mask)

        voxel_features = torch.stack(voxel_features_batch, dim=0)
        voxel_mask = torch.stack(voxel_mask_batch, dim=0)

        return voxel_features, voxel_coords_batch, voxel_mask


class LidarEncoder(nn.Module):
    """
    LiDAR 3D backbone encoder following BEVFusion's approach.

    Encodes LiDAR point clouds into voxel features using a lightweight
    3D convolutional network. The output voxel features are aligned with
    the camera occupancy prediction grid.

    Architecture (inspired by BEVFusion LiDAR branch):
      - Voxelization
      - 3D Conv layers (downsample + upsample skip connections)
      - Output: dense voxel features [B, C, nx, ny, nz]

    Args:
        in_channels: Input point feature dimension (default 5: x,y,z,intensity,time).
        out_channels: Output voxel feature dimension.
        pc_range: Point cloud range.
        voxel_dims: Voxel grid dimensions [nx, ny, nz].
    """

    def __init__(
        self,
        in_channels: int = 5,
        out_channels: int = 256,
        pc_range: list = None,
        voxel_dims: list = None,
    ):
        super().__init__()
        self.pc_range = pc_range or [-40, -40, -1.0, 40, 40, 5.4]
        self.voxel_dims = voxel_dims or [200, 200, 16]
        self.out_channels = out_channels

        self.voxelizer = DynamicVoxelizer(
            pc_range=self.pc_range,
            voxel_dims=self.voxel_dims,
        )

        # Lightweight 3D conv encoder (UNet-like with skip connections)
        # Following BEVFusion's sparse-to-dense design but in 3D

        # Input: [B, 5, 200, 200, 16] -> encode
        self.enc_conv1 = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
        )
        self.enc_conv2 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )
        self.enc_conv3 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
        )

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv3d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.Conv3d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
        )

        # Decoder (upsample back to original voxel dims)
        self.dec_conv3 = nn.Sequential(
            nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
        )
        self.dec_conv2 = nn.Sequential(
            nn.ConvTranspose3d(256, 64, kernel_size=2, stride=2, bias=False),  # 128 + 128
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )
        self.dec_conv1 = nn.Sequential(
            nn.ConvTranspose3d(128, 32, kernel_size=2, stride=2, bias=False),  # 64 + 64
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
        )

        # Final projection
        self.out_conv = nn.Sequential(
            nn.Conv3d(64, out_channels, kernel_size=3, padding=1, bias=False),  # 32 + 32
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, points: list) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode LiDAR point clouds into voxel features.

        Args:
            points: List of [N_i, C] point clouds per batch item.
                    Each has at least 5 channels: x, y, z, intensity, time_lag.

        Returns:
            voxel_features: [B, out_channels, nx, ny, nz] dense voxel features.
            voxel_mask: [B, nx, ny, nz] boolean mask of non-empty voxels.
        """
        # Voxelize
        voxel_feats, _, voxel_mask = self.voxelizer(points)
        # voxel_feats: [B, nx, ny, nz, C]

        # Convert to [B, C, nx, ny, nz] for 3D conv
        x = voxel_feats.permute(0, 4, 1, 2, 3).contiguous()
        # Need consistent spatial dimensions

        B, C, nx, ny, nz = x.shape

        # Encode
        e1 = self.enc_conv1(x)       # [B, 32, 200, 200, 16]
        e2 = self.enc_conv2(e1)      # [B, 64, 100, 100, 8]
        e3 = self.enc_conv3(e2)      # [B, 128, 50, 50, 4]

        # Bottleneck
        b = self.bottleneck(e3)      # [B, 256, 25, 25, 2]

        # Decode with skip connections
        d3 = self.dec_conv3(b)       # [B, 128, 50, 50, 4]
        d3 = torch.cat([d3, e3], dim=1)  # [B, 256, ...]

        d2 = self.dec_conv2(d3)      # [B, 64, 100, 100, 8]
        d2 = torch.cat([d2, e2], dim=1)  # [B, 128, ...]

        d1 = self.dec_conv1(d2)      # [B, 32, 200, 200, 16]
        d1 = torch.cat([d1, e1], dim=1)  # [B, 64, ...]

        out = self.out_conv(d1)      # [B, 256, 200, 200, 16]

        return out, voxel_mask


class LidarVoxelFeatureExtractor(nn.Module):
    """
    Simplified LiDAR voxel feature extractor.

    A lightweight alternative that directly maps LiDAR point features
    to voxel features using learned point-wise MLPs followed by
    voxel-wise max pooling. Suitable when full 3D convolutions are
    too expensive or when the occupancy grid is already sparse.

    Args:
        in_channels: Input point feature dimension.
        out_channels: Output voxel feature dimension.
        pc_range: Point cloud range.
        voxel_dims: Voxel grid dimensions [nx, ny, nz].
        num_mlp_layers: Number of MLP layers for point feature encoding.
    """

    def __init__(
        self,
        in_channels: int = 5,
        out_channels: int = 256,
        pc_range: list = None,
        voxel_dims: list = None,
        num_mlp_layers: int = 3,
    ):
        super().__init__()
        self.pc_range = pc_range or [-40, -40, -1.0, 40, 40, 5.4]
        self.voxel_dims = voxel_dims or [200, 200, 16]
        self.out_channels = out_channels

        # MLP for per-point feature encoding
        mlp = []
        prev_dim = in_channels
        hidden_dim = out_channels
        for i in range(num_mlp_layers):
            mlp.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
            ])
            prev_dim = hidden_dim
        self.point_mlp = nn.Sequential(*mlp)

    def forward(self, points: list, voxel_indices: torch.Tensor = None) -> torch.Tensor:
        """
        Extract voxel features from LiDAR points.

        Args:
            points: List of [N_i, C] point clouds per batch.
            voxel_indices: Optional [B, N_vox, 3] sparse voxel indices to
                          extract features for (from camera stream).

        Returns:
            voxel_feats: [B, N_vox, out_channels] or [B, out_channels, nx, ny, nz]
                         sparse or dense voxel features.
        """
        B = len(points)
        nx, ny, nz = self.voxel_dims
        device = points[0].device

        batch_feats = []

        for b in range(B):
            pts = points[b]  # [N, C]
            xyz = pts[:, :3]

            # Compute voxel indices
            vx = ((xyz[:, 0] - self.pc_range[0]) / (
                (self.pc_range[3] - self.pc_range[0]) / nx
            )).long()
            vy = ((xyz[:, 1] - self.pc_range[1]) / (
                (self.pc_range[4] - self.pc_range[1]) / ny
            )).long()
            vz = ((xyz[:, 2] - self.pc_range[2]) / (
                (self.pc_range[5] - self.pc_range[2]) / nz
            )).long()

            # Filter
            valid = (vx >= 0) & (vx < nx) & (vy >= 0) & (vy < ny) & (vz >= 0) & (vz < nz)
            vx, vy, vz = vx[valid], vy[valid], vz[valid]
            pts_valid = pts[valid]

            if vx.numel() == 0:
                if voxel_indices is not None:
                    batch_feats.append(
                        torch.zeros(voxel_indices[b].shape[0], self.out_channels, device=device)
                    )
                else:
                    batch_feats.append(
                        torch.zeros(nx * ny * nz, self.out_channels, device=device)
                    )
                continue

            # Encode point features
            point_feats = self.point_mlp(pts_valid)  # [N_valid, out_channels]

            # Aggregate per voxel
            linear_idx = vx * (ny * nz) + vy * nz + vz
            unique_idx, inverse_idx = torch.unique(linear_idx, return_inverse=True)

            # Max pool per voxel
            voxel_feat = torch.zeros(len(unique_idx), self.out_channels, device=device)
            voxel_feat.scatter_reduce_(
                0,
                inverse_idx.unsqueeze(-1).expand(-1, self.out_channels),
                point_feats,
                reduce='amax',
            )

            if voxel_indices is not None:
                # Map to requested voxel indices
                req_indices = voxel_indices[b]  # [N_vox, 3]
                req_linear = (
                    req_indices[:, 0] * (ny * nz)
                    + req_indices[:, 1] * nz
                    + req_indices[:, 2]
                )

                # Build lookup
                feat_map = torch.zeros(nx * ny * nz, self.out_channels, device=device)
                feat_map[unique_idx] = voxel_feat
                batch_feats.append(feat_map[req_linear])
            else:
                dense = torch.zeros(nx, ny, nz, self.out_channels, device=device)
                vx_unique = unique_idx // (ny * nz)
                vy_unique = (unique_idx // nz) % ny
                vz_unique = unique_idx % nz
                dense[vx_unique, vy_unique, vz_unique] = voxel_feat
                dense = dense.permute(3, 0, 1, 2).contiguous()  # [C, nx, ny, nz]
                batch_feats.append(dense)

        if voxel_indices is not None:
            return torch.stack(batch_feats, dim=0)  # [B, N_vox, C]
        else:
            return torch.stack(batch_feats, dim=0)  # [B, C, nx, ny, nz]
