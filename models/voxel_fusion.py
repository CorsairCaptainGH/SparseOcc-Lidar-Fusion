"""
Camera-LiDAR Voxel Fusion Module for SparseOcc-Lidar.

Reference: BEVFusion (Liu et al., 2023) - adapted from BEV-level fusion
to voxel-level (3D) fusion.

The fusion approach:
  1. Camera voxel features and LiDAR voxel features are aligned in the
     same 3D coordinate frame (ego-vehicle coordinates).
  2. Gated fusion: learnable gate decides per-voxel weighting of each modality.
  3. Output: fused voxel features for downstream occupancy prediction.

Key difference from BEVFusion: BEVFusion fuses after compressing Z dimension
(BEV-level). Here we fuse at the full 3D voxel level to preserve height
information for occupancy prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VoxelFusion(nn.Module):
    """
    Camera-LiDAR voxel-level fusion module.

    Fuses camera voxel features (from the sparse voxel decoder) with
    LiDAR voxel features (from the LiDAR encoder) at each valid voxel
    position.

    Args:
        embed_dims: Feature dimension for both modalities.
        fusion_type: Type of fusion:
            - 'concat': Concatenation + linear projection.
            - 'gated': Gated fusion (sigmoid gate, like BEVFusion).
            - 'additive': Simple addition with learnable weights.
            - 'cross_attn': Cross-attention between modalities.
            - 'concat_gated': Concatenation + gated weighting.
    """

    def __init__(
        self,
        embed_dims: int = 256,
        fusion_type: str = 'concat_gated',
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dims = embed_dims
        self.fusion_type = fusion_type

        if fusion_type == 'concat':
            self.fusion_proj = nn.Sequential(
                nn.Linear(embed_dims * 2, embed_dims),
                nn.LayerNorm(embed_dims),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dims, embed_dims),
            )

        elif fusion_type == 'gated':
            # BEVFusion-style: gate from concatenated features
            self.gate = nn.Sequential(
                nn.Linear(embed_dims * 2, embed_dims),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dims, embed_dims),
                nn.Sigmoid(),
            )

        elif fusion_type == 'additive':
            self.cam_weight = nn.Parameter(torch.ones(1))
            self.lidar_weight = nn.Parameter(torch.ones(1))

        elif fusion_type == 'cross_attn':
            # Camera voxels attend to LiDAR voxels
            self.cross_attn = nn.MultiheadAttention(
                embed_dims, num_heads=8, dropout=dropout, batch_first=True
            )
            self.norm = nn.LayerNorm(embed_dims)
            self.ffn = nn.Sequential(
                nn.Linear(embed_dims, embed_dims * 2),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dims * 2, embed_dims),
            )
            self.norm2 = nn.LayerNorm(embed_dims)

        elif fusion_type == 'concat_gated':
            # Concatenation + projection, then gated combination
            self.fusion_proj = nn.Sequential(
                nn.Linear(embed_dims * 2, embed_dims),
                nn.LayerNorm(embed_dims),
                nn.ReLU(inplace=True),
            )
            self.gate = nn.Sequential(
                nn.Linear(embed_dims * 2, embed_dims),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dims, embed_dims),
                nn.Sigmoid(),
            )
            self.out_proj = nn.Sequential(
                nn.Linear(embed_dims, embed_dims),
                nn.LayerNorm(embed_dims),
                nn.ReLU(inplace=True),
            )

        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type}")

    def forward(
        self,
        cam_voxel_feat: torch.Tensor,
        lidar_voxel_feat: torch.Tensor,
        cam_voxel_coords: torch.Tensor = None,
        lidar_voxel_coords: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Fuse camera and LiDAR voxel features.

        Args:
            cam_voxel_feat: [B, N, C] camera voxel features (sparse).
            lidar_voxel_feat: [B, N, C] or [B, C, nx, ny, nz] LiDAR voxel features.
            cam_voxel_coords: [B, N, 3] voxel indices for camera features.
            lidar_voxel_coords: [B, M, 3] voxel indices for LiDAR features (optional).

        Returns:
            fused_feat: [B, N, C] fused voxel features (same shape as cam input).
        """
        # If LiDAR features are dense, extract at camera voxel positions
        if len(lidar_voxel_feat.shape) == 5:
            # [B, C, nx, ny, nz] -> extract at cam_voxel_coords
            B, C, nx, ny, nz = lidar_voxel_feat.shape
            batch_idx = torch.arange(B, device=lidar_voxel_feat.device)[:, None]
            lidar_feat = lidar_voxel_feat[
                batch_idx,
                :,
                cam_voxel_coords[..., 0],
                cam_voxel_coords[..., 1],
                cam_voxel_coords[..., 2],
            ]  # [B, N, C]
            if lidar_feat.dim() == 3:
                lidar_feat = lidar_feat.permute(0, 2, 1)  # [B, C, N] -> [B, N, C]
        else:
            # Already [B, N, C]
            lidar_feat = lidar_voxel_feat

        # Ensure same shape
        assert cam_voxel_feat.shape[:2] == lidar_feat.shape[:2], (
            f"Shape mismatch: cam={cam_voxel_feat.shape}, lidar={lidar_feat.shape}"
        )

        # Apply fusion
        if self.fusion_type == 'concat':
            fused = self.fusion_proj(torch.cat([cam_voxel_feat, lidar_feat], dim=-1))

        elif self.fusion_type == 'gated':
            combined = torch.cat([cam_voxel_feat, lidar_feat], dim=-1)
            gate = self.gate(combined)
            fused = gate * cam_voxel_feat + (1 - gate) * lidar_feat

        elif self.fusion_type == 'additive':
            fused = self.cam_weight * cam_voxel_feat + self.lidar_weight * lidar_feat

        elif self.fusion_type == 'cross_attn':
            # Camera voxel features query LiDAR voxel features
            attn_out, _ = self.cross_attn(
                query=cam_voxel_feat,
                key=lidar_feat,
                value=lidar_feat,
            )
            fused = self.norm(cam_voxel_feat + attn_out)
            fused = self.norm2(fused + self.ffn(fused))

        elif self.fusion_type == 'concat_gated':
            # Concat then gate
            combined = torch.cat([cam_voxel_feat, lidar_feat], dim=-1)
            projected = self.fusion_proj(combined)
            gate = self.gate(combined)
            fused = gate * projected + (1 - gate) * lidar_feat
            fused = self.out_proj(fused)

        return fused


class DenseVoxelFusion(nn.Module):
    """
    Dense voxel-level fusion for full 3D volume.

    Operates on dense [B, C, nx, ny, nz] tensors from both modalities.
    Uses 3D convolutions for spatial-aware fusion.

    Args:
        in_channels: Input channels per modality.
        out_channels: Output fused channels.
    """

    def __init__(self, in_channels: int = 256, out_channels: int = 256):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # 3D convolution for spatial fusion
        self.spatial_fusion = nn.Sequential(
            nn.Conv3d(in_channels * 2, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Channel attention
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(out_channels, out_channels // 8, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels // 8, out_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        cam_feat: torch.Tensor,
        lidar_feat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            cam_feat: [B, C, nx, ny, nz] camera voxel feature volume.
            lidar_feat: [B, C, nx, ny, nz] LiDAR voxel feature volume.

        Returns:
            fused: [B, C, nx, ny, nz] fused voxel features.
        """
        assert cam_feat.shape == lidar_feat.shape

        # Concatenate along channel dim
        concat = torch.cat([cam_feat, lidar_feat], dim=1)  # [B, 2C, nx, ny, nz]

        # Spatial fusion via 3D conv
        fused = self.spatial_fusion(concat)

        # Channel attention
        ch_attn = self.channel_attn(fused)
        fused = fused * ch_attn + fused  # Residual

        return fused
