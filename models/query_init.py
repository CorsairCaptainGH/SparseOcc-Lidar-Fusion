"""
RTDETR-style Query Initialization for SparseOcc-Lidar.

Reference: RTDETR (Lv et al., 2023) - "DETRs Beat YOLOs on Real-time
Object Detection"

Instead of random/zero-initialized voxel queries, this module generates
initial queries from encoder features (LiDAR voxel features or camera
voxel features) following RTDETR's uncertainty-minimal query selection:

  1. Score each candidate voxel position using a learned scoring head.
  2. Select top-K positions based on predicted occupancy confidence.
  3. Use the features at selected positions as initial query features.
  4. Use the selected voxel coordinates as initial query positions.

This is analogous to RTDETR selecting top-K encoder spatial features
as decoder object queries, but adapted for 3D voxel queries.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VoxelQueryScorer(nn.Module):
    """
    Scores voxel positions for query selection.

    Takes voxel features from either LiDAR or camera encoder and predicts
    per-voxel occupancy confidence scores. Top-K voxels are selected as
    initial queries.

    Args:
        in_channels: Input feature dimension.
        embed_dims: Output query feature dimension.
        num_classes: Number of occupancy classes (for auxiliary scoring).
    """

    def __init__(
        self,
        in_channels: int = 256,
        embed_dims: int = 256,
        num_classes: int = 18,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.embed_dims = embed_dims

        # Feature projection
        self.enc_output = nn.Sequential(
            nn.Linear(in_channels, embed_dims),
            nn.LayerNorm(embed_dims),
            nn.ReLU(inplace=True),
        )

        # Scoring head (class-agnostic occupancy score, like RTDETR's agnostic mode)
        self.score_head = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, 1),
        )

        # Optional: semantic classification head (auxiliary, like RTDETR)
        self.class_head = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, num_classes - 1),  # exclude "free" class
        )

    def forward(
        self, voxel_features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Score voxel features.

        Args:
            voxel_features: [B, N, C] voxel features.

        Returns:
            scores: [B, N, 1] per-voxel occupancy confidence.
            class_logits: [B, N, num_classes-1] auxiliary class predictions.
        """
        encoded = self.enc_output(voxel_features)
        scores = self.score_head(encoded)  # [B, N, 1]
        class_logits = self.class_head(encoded)  # [B, N, num_cls-1]
        return scores, class_logits


class RTDETRQueryInit(nn.Module):
    """
    RTDETR-style voxel query initialization.

    Generates initial voxel queries from LiDAR or camera voxel features
    by selecting top-K positions based on predicted occupancy scores.

    This replaces the original SparseOCC initialization:
      query_coord = generate_grid(voxel_dim, interval)  # uniform grid
      query_feat = torch.zeros(...)                       # zero init

    With feature-driven initialization:
      scores = score_head(voxel_features)                 # predict occupancy
      topk_indices = topk(scores, K)                       # select top-K
      query_coord = voxel_coords[topk_indices]             # from selected positions
      query_feat = voxel_features[topk_indices]            # from selected features

    Args:
        embed_dims: Feature dimension.
        num_queries: Number of initial voxel queries (used for coarsest level).
        pc_range: Point cloud range.
        score_source: Source for scoring:
            - 'lidar': Score from LiDAR voxel features.
            - 'camera': Score from camera voxel features.
            - 'both': Average scores from both modalities.
        query_init_mode: How to initialize query features:
            - 'feature': Use encoder features directly (like RTDETR default).
            - 'projected': Use projected encoder features.
            - 'zero': Fallback to zero init.
    """

    def __init__(
        self,
        embed_dims: int = 256,
        num_queries: int = 1250,
        pc_range: list = None,
        score_source: str = 'lidar',
        query_init_mode: str = 'feature',
        num_classes: int = 18,
        topk_coef: float = 1.0,
    ):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_queries = num_queries
        self.pc_range = pc_range or [-40, -40, -1.0, 40, 40, 5.4]
        self.score_source = score_source
        self.query_init_mode = query_init_mode
        self.topk_coef = topk_coef  # Multiplier for num_queries during scoring

        # Scorer for LiDAR features
        if score_source in ['lidar', 'both']:
            self.lidar_scorer = VoxelQueryScorer(
                in_channels=embed_dims,
                embed_dims=embed_dims,
                num_classes=num_classes,
            )

        # Scorer for camera features
        if score_source in ['camera', 'both']:
            self.camera_scorer = VoxelQueryScorer(
                in_channels=embed_dims,
                embed_dims=embed_dims,
                num_classes=num_classes,
            )

        # Optional: learned query embedding for cases when feature init fails
        if query_init_mode != 'feature':
            self.query_embed = nn.Embedding(num_queries, embed_dims)

        # Position encoding for initial query coordinates
        self.coord_encoder = nn.Sequential(
            nn.Linear(3, embed_dims),
            nn.LayerNorm(embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
        )

    def _get_scores(
        self,
        lidar_features: torch.Tensor = None,
        camera_features: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Compute occupancy scores from available features.

        Args:
            lidar_features: [B, N, C] LiDAR voxel features.
            camera_features: [B, N, C] Camera voxel features.

        Returns:
            scores: [B, N, 1] combined occupancy scores.
        """
        scores_list = []

        if self.score_source in ['lidar', 'both'] and lidar_features is not None:
            lidar_scores, _ = self.lidar_scorer(lidar_features)
            scores_list.append(lidar_scores)

        if self.score_source in ['camera', 'both'] and camera_features is not None:
            cam_scores, _ = self.camera_scorer(camera_features)
            scores_list.append(cam_scores)

        if len(scores_list) == 0:
            return None
        elif len(scores_list) == 1:
            return scores_list[0]
        else:
            return (scores_list[0] + scores_list[1]) / 2.0

    def forward(
        self,
        lidar_features: torch.Tensor = None,
        camera_features: torch.Tensor = None,
        candidate_coords: torch.Tensor = None,
        candidate_mask: torch.Tensor = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Generate initial voxel queries using RTDETR-style selection.

        Args:
            lidar_features: [B, N, C] or [B, C, nx, ny, nz] LiDAR voxel features.
            camera_features: [B, N, C] camera voxel features.
            candidate_coords: [B, N, 3] candidate voxel coordinates.
                              If None, uses a uniform grid.
            candidate_mask: [B, N] optional mask for valid candidates.

        Returns:
            query_coord: [B, num_queries, 3] initial voxel query coordinates.
            query_feat: [B, num_queries, C] initial voxel query features.
        """
        if camera_features is not None:
            B = camera_features.shape[0]
        elif lidar_features is not None:
            B = lidar_features.shape[0]
        elif candidate_coords is not None:
            B = candidate_coords.shape[0]
        else:
            B = 1  # fallback
        if camera_features is not None:
            device = camera_features.device
        elif lidar_features is not None:
            device = lidar_features.device
        elif candidate_coords is not None:
            device = candidate_coords.device
        else:
            device = 'cuda'

        # Align features to candidate coordinates
        if lidar_features is not None and len(lidar_features.shape) == 5:
            # Dense [B, C, nx, ny, nz] -> extract at candidate_coords
            B_l, C, nx, ny, nz = lidar_features.shape
            if candidate_coords is None:
                # Generate full grid
                x = torch.arange(nx, device=device)
                y = torch.arange(ny, device=device)
                z = torch.arange(nz, device=device)
                grid = torch.stack(torch.meshgrid(x, y, z, indexing='ij'), dim=-1)
                candidate_coords = grid.reshape(1, -1, 3).expand(B, -1, -1)

            batch_idx = torch.arange(B, device=device)[:, None, None]
            lidar_aligned = lidar_features[
                batch_idx, :, candidate_coords[..., 0], candidate_coords[..., 1], candidate_coords[..., 2]
            ]
            # [B, C, N] -> [B, N, C]
            lidar_aligned = lidar_aligned.permute(0, 2, 1)
            lidar_features = lidar_aligned

        if camera_features is None and lidar_features is None and candidate_coords is None:
            raise ValueError("At least one of lidar_features, camera_features, or candidate_coords must be provided")

        N = candidate_coords.shape[1] if candidate_coords is not None else lidar_features.shape[1]

        # Generate candidate coordinates if not provided
        if candidate_coords is None:
            # Dense grid at the coarsest level
            voxel_dim = [200, 200, 16]
            interval = 8  # coarsest level
            grid_range = [
                torch.arange(0, voxel_dim[axis], interval, device=device)
                for axis in range(3)
            ]
            grid = torch.stack(
                torch.meshgrid(grid_range[0], grid_range[1], grid_range[2], indexing='ij'),
                dim=-1
            )
            candidate_coords = grid.view(1, -1, 3).expand(B, -1, -1)  # [B, N, 3]

        # Compute scores
        scores = self._get_scores(
            lidar_features=lidar_features,
            camera_features=camera_features,
        )

        if scores is None:
            # Fallback: uniform sampling
            query_coord = candidate_coords[:, :self.num_queries]
            if self.query_init_mode == 'feature':
                query_feat = torch.zeros(B, self.num_queries, self.embed_dims, device=device)
            else:
                query_feat = self.query_embed.weight[None].expand(B, -1, -1)
            return query_coord, query_feat

        # Apply candidate mask if provided
        if candidate_mask is not None:
            scores = scores.masked_fill(
                ~candidate_mask.unsqueeze(-1), float('-inf')
            )

        # Top-K selection (RTDETR-style: select by max score)
        K = min(self.num_queries, scores.shape[1])
        topk_scores, topk_indices = torch.topk(
            scores.squeeze(-1), k=K, dim=1
        )  # [B, K]

        # Gather selected coordinates
        batch_idx = torch.arange(B, device=device)[:, None].expand(-1, K)
        query_coord = candidate_coords[batch_idx, topk_indices]  # [B, K, 3]

        # Initialize query features
        if self.query_init_mode == 'feature':
            # Use encoder features at selected positions
            if camera_features is not None:
                query_feat = camera_features[batch_idx, topk_indices]
            else:
                query_feat = lidar_features[batch_idx, topk_indices]
        elif self.query_init_mode == 'projected':
            # Project features through a learned transformation
            if camera_features is not None:
                raw_feat = camera_features[batch_idx, topk_indices]
            else:
                raw_feat = lidar_features[batch_idx, topk_indices]
            query_feat = self.coord_encoder(
                query_coord.float() / torch.tensor(
                    [200., 200., 16.], device=device
                )
            )
        elif self.query_init_mode == 'zero':
            query_feat = torch.zeros(B, K, self.embed_dims, device=device)
        else:
            raise ValueError(f"Unknown query_init_mode: {self.query_init_mode}")

        # Pad if fewer than num_queries selected
        if K < self.num_queries:
            pad_coord = torch.zeros(
                B, self.num_queries - K, 3, dtype=query_coord.dtype, device=device
            )
            pad_feat = torch.zeros(
                B, self.num_queries - K, self.embed_dims, device=device
            )
            query_coord = torch.cat([query_coord, pad_coord], dim=1)
            query_feat = torch.cat([query_feat, pad_feat], dim=1)

        return query_coord, query_feat
