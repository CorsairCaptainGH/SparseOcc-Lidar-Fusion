"""
Sparse Voxel Decoder with LiDAR Fusion for SparseOcc-Lidar.

Modified from the original SparseOCC SparseVoxelDecoder to incorporate:
  1. 3D Rotary Position Encoding (replaces learnable MLP position encoder)
  2. RTDETR-style query initialization (from LiDAR/camera features)
  3. Camera-LiDAR voxel fusion at each decoder layer
  4. LiDAR-guided top-K sparsification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule
from mmcv.cnn.bricks.transformer import FFN

# Import shared components from SparseOCC (symlinked or copied)
import sys
sys.path.append('/home/cyb/projects/Learning/SparseOCC/SparseOcc-main')
from models.sparsebev_transformer import (
    SparseBEVSelfAttention, SparseBEVSampling, AdaptiveMixing
)
from models.utils import generate_grid, batch_indexing
from models.bbox.utils import encode_bbox

# Import new LiDAR-aware components
from rotary_3d_pos_enc import Rotary3DPositionEncoding, Rotary3DMultiheadAttention
from voxel_fusion import VoxelFusion
from query_init import RTDETRQueryInit


def index2point(coords, pc_range, voxel_size):
    """Convert voxel indices to world coordinates."""
    coords = coords * voxel_size
    coords = coords + torch.tensor(pc_range[:3], device=coords.device)
    return coords


def point2bbox(coords, box_size):
    """Convert points to bounding boxes of fixed size."""
    wlh = torch.ones_like(coords.float()) * box_size
    bboxes = torch.cat([coords, wlh], dim=-1)
    return bboxes


def _normalize_feat_shape(feat, expected_n):
    """Normalize LiDAR feature shape to [B, N, C] from various indexing outputs.

    Advanced indexing on dense voxel grids [B, C, W, H, D] with
    batch_idx[:, None, None] produces [B, 1, N, C]. This helper
    squeezes and permutes as needed to get [B, N, C].
    """
    if feat is None:
        return None
    # Squeeze singleton dims (e.g., [B, 1, N, C] -> [B, N, C])
    while feat.dim() > 3 and feat.shape[1] == 1:
        feat = feat.squeeze(1)
    # If channels ended up in position 1 instead of 2, permute
    if feat.dim() == 3 and feat.shape[1] != expected_n:
        feat = feat.permute(0, 2, 1)  # [B, C, N] -> [B, N, C]
    return feat


def upsample(pre_feat, pre_coords, interval):
    """Upsample voxel features by factor of 2 (1->8 sub-voxels)."""
    pos_list = [0, 1, 2, [0, 1], [0, 2], [1, 2], [0, 1, 2]]
    # Normalize shapes to 3D
    pre_feat = pre_feat.reshape(pre_feat.shape[0], -1, pre_feat.shape[-1])
    pre_coords = pre_coords.reshape(pre_coords.shape[0], -1, 3)
    bs, num_query, num_channels = pre_feat.shape

    up_feat = pre_feat.reshape(bs, num_query, 8, num_channels // 8)
    up_coords = pre_coords.unsqueeze(2).repeat(1, 1, 8, 1).contiguous()
    for i in range(len(pos_list)):
        up_coords[:, :, i + 1, pos_list[i]] += interval

    up_feat = up_feat.reshape(bs, -1, num_channels // 8)
    up_coords = up_coords.reshape(bs, -1, 3)

    return up_feat, up_coords


class SparseVoxelDecoderLidar(BaseModule):
    """
    Sparse Voxel Decoder with LiDAR fusion.

    Modifications from original SparseVoxelDecoder:
      - Uses 3D Rotary Position Encoding for voxel positions.
      - Initializes voxel queries from LiDAR/camera features (RTDETR-style).
      - Fuses LiDAR voxel features at each decoder layer.
      - LiDAR-aware top-K sparsification.

    Args:
        embed_dims: Feature dimension.
        num_layers: Number of coarse-to-fine decoder layers.
        num_frames: Number of temporal frames.
        num_points: Sampling points per group.
        num_groups: Feature channel groups.
        num_levels: FPN feature levels.
        num_classes: Number of occupancy classes.
        semantic: Whether to output semantic predictions.
        topk_training: Top-K values per layer during training.
        topk_testing: Top-K values per layer during testing.
        pc_range: Point cloud range.
        fusion_type: Type of voxel fusion ('concat_gated', 'gated', 'cross_attn', etc.).
        query_init_source: Source for query init ('lidar', 'camera', 'both').
    """

    def __init__(self,
                 embed_dims=None,
                 num_layers=None,
                 num_frames=None,
                 num_points=None,
                 num_groups=None,
                 num_levels=None,
                 num_classes=None,
                 semantic=False,
                 topk_training=None,
                 topk_testing=None,
                 pc_range=None,
                 fusion_type='concat_gated',
                 query_init_source='lidar',
                 num_queries=100):
        super().__init__()

        self.embed_dims = embed_dims
        self.num_frames = num_frames
        self.num_layers = num_layers
        self.pc_range = pc_range
        self.semantic = semantic
        self.voxel_dim = [200, 200, 16]
        self.topk_training = topk_training
        self.topk_testing = topk_testing
        self.fusion_type = fusion_type

        # 3D Rotary Position Encoding (replaces learnable position_encoder)
        self.rotary_pos_enc = Rotary3DPositionEncoding(
            embed_dims=embed_dims,
            pc_range=pc_range,
            voxel_size=0.4,
        )

        # RTDETR-style query initialization
        self.query_init = RTDETRQueryInit(
            embed_dims=embed_dims,
            num_queries=num_queries,  # Use config value (default 100)
            pc_range=pc_range,
            score_source=query_init_source,
            query_init_mode='feature',
            num_classes=num_classes,
        )

        # Voxel fusion modules (one per decoder layer)
        self.fusion_layers = nn.ModuleList()
        for i in range(num_layers):
            self.fusion_layers.append(
                VoxelFusion(
                    embed_dims=embed_dims,
                    fusion_type=fusion_type,
                )
            )

        # Decoder layers
        self.decoder_layers = nn.ModuleList()
        self.lift_feat_heads = nn.ModuleList()

        if semantic:
            self.seg_pred_heads = nn.ModuleList()

        for i in range(num_layers):
            self.decoder_layers.append(
                SparseVoxelDecoderLayerLidar(
                    embed_dims=embed_dims,
                    num_frames=num_frames,
                    num_points=num_points // (2 ** i),
                    num_groups=num_groups,
                    num_levels=num_levels,
                    pc_range=pc_range,
                    self_attn=i in [0, 1],
                    rotary_pos_enc=self.rotary_pos_enc,
                )
            )
            self.lift_feat_heads.append(nn.Sequential(
                nn.Linear(embed_dims, embed_dims * 8),
                nn.ReLU(inplace=True)
            ))

            if semantic:
                self.seg_pred_heads.append(nn.Linear(embed_dims, num_classes))

    @torch.no_grad()
    def init_weights(self):
        for i in range(len(self.decoder_layers)):
            self.decoder_layers[i].init_weights()

    def forward(self, mlvl_feats, img_metas, lidar_voxel_feats=None,
                lidar_points=None):
        """
        Forward pass with LiDAR fusion.

        Args:
            mlvl_feats: Multi-level image features.
            img_metas: Image metadata.
            lidar_voxel_feats: [B, C, 200, 200, 16] dense LiDAR voxel features
                              from LidarEncoder.
            lidar_points: List of [N_i, C] LiDAR point clouds (for query init).

        Returns:
            occ_preds: List of (occ_loc, occ_pred, seg_pred, mask_feat, scale)
                       per decoder layer.
        """
        occ_preds = []
        topk = self.topk_training if self.training else self.topk_testing
        B = len(img_metas)

        # ---- RTDETR-style query initialization ----
        # Build initial candidate coordinates (coarse grid)
        interval = 2 ** self.num_layers  # 8
        candidate_coords = generate_grid(self.voxel_dim, interval).expand(B, -1, -1)  # [B, 1250, 3]

        # Generate LiDAR features at candidate coordinates
        lidar_candidate_feats = None
        if lidar_voxel_feats is not None:
            # Extract LiDAR features at candidate voxel positions
            batch_idx = torch.arange(B, device=lidar_voxel_feats.device)
            lidar_candidate_feats = lidar_voxel_feats[
                batch_idx[:, None, None],
                :,
                candidate_coords[..., 0].clamp(0, self.voxel_dim[0] - 1),
                candidate_coords[..., 1].clamp(0, self.voxel_dim[1] - 1),
                candidate_coords[..., 2].clamp(0, self.voxel_dim[2] - 1),
            ]  # [B, 1, N, C]
            # Normalize to [B, N, C]
            lidar_candidate_feats = _normalize_feat_shape(
                lidar_candidate_feats, candidate_coords.shape[1])

        # Camera features are not yet available at init, use LiDAR to initialize
        query_coord, query_feat = self.query_init(
            lidar_features=lidar_candidate_feats,
            camera_features=None,  # Not yet available; LiDAR-only init
            candidate_coords=candidate_coords,
        )
        # Normalize shapes to 3D [B, N, C/D]
        query_coord = query_coord.reshape(B, -1, 3)
        query_feat = query_feat.reshape(B, -1, query_feat.shape[-1])

        for i, layer in enumerate(self.decoder_layers):
            interval = 2 ** (self.num_layers - i)  # 8, 4, 2

            # Normalize shapes to 3D [B, N, C/D]
            query_feat = query_feat.reshape(B, -1, query_feat.shape[-1])
            query_coord = query_coord.reshape(B, -1, 3)

            # Convert voxel index coords to world coordinates
            query_bbox = index2point(query_coord, self.pc_range, voxel_size=0.4)
            query_bbox = point2bbox(query_bbox, box_size=0.4 * interval)
            query_bbox = encode_bbox(query_bbox, pc_range=self.pc_range)

            # ---- Camera-LiDAR Fusion ----
            if lidar_voxel_feats is not None:
                # Extract LiDAR features at current query positions
                batch_idx = torch.arange(B, device=lidar_voxel_feats.device)
                lidar_feat_at_queries = lidar_voxel_feats[
                    batch_idx[:, None, None],
                    :,
                    query_coord[..., 0].clamp(0, self.voxel_dim[0] - 1),
                    query_coord[..., 1].clamp(0, self.voxel_dim[1] - 1),
                    query_coord[..., 2].clamp(0, self.voxel_dim[2] - 1),
                ]
                lidar_feat_at_queries = _normalize_feat_shape(
                    lidar_feat_at_queries, query_coord.shape[1])

                # Fuse camera features (query_feat) with LiDAR features
                cam_feat = query_feat
                if cam_feat.dim() == 4:
                    cam_feat = cam_feat.squeeze(1)

                # Only fuse if channel dimensions match
                if cam_feat.shape[-1] == lidar_feat_at_queries.shape[-1]:
                    query_feat = self.fusion_layers[i](
                        cam_voxel_feat=cam_feat,
                        lidar_voxel_feat=lidar_feat_at_queries,
                    )
                else:
                    # Channel mismatch, skip fusion
                    query_feat = cam_feat
                # Force 3D after fusion
                query_feat = query_feat.reshape(B, -1, query_feat.shape[-1])

            # ---- Decoder layer forward pass ----
            query_feat = layer(query_feat, query_bbox, mlvl_feats, img_metas)
            # Force 3D after layer
            query_feat = query_feat.reshape(B, -1, query_feat.shape[-1])

            # ---- Upsample 2x ----
            query_feat = self.lift_feat_heads[i](query_feat)
            query_feat_2x, query_coord_2x = upsample(
                query_feat, query_coord, interval // 2
            )

            # ---- Semantic prediction ----
            if self.semantic:
                seg_pred_2x = self.seg_pred_heads[i](query_feat_2x)
            else:
                seg_pred_2x = None

            # ---- Sparsification ----
            if seg_pred_2x is not None:
                non_free_prob = 1 - F.softmax(seg_pred_2x, dim=-1)[..., -1]
            else:
                non_free_prob = torch.ones(
                    B, query_feat_2x.shape[1], device=query_feat_2x.device
                )

            # LiDAR-guided sparsification boost
            if lidar_voxel_feats is not None:
                # Boost scores at positions where LiDAR has points
                batch_idx = torch.arange(B, device=lidar_voxel_feats.device)[:, None, None]
                lidar_mask = (lidar_voxel_feats.sum(dim=1) != 0).float()  # [B, 200, 200, 16]
                lidar_boost = lidar_mask[
                    batch_idx,
                    query_coord_2x[..., 0].clamp(0, self.voxel_dim[0] - 1),
                    query_coord_2x[..., 1].clamp(0, self.voxel_dim[1] - 1),
                    query_coord_2x[..., 2].clamp(0, self.voxel_dim[2] - 1),
                ].squeeze(2)  # [B, N]
                non_free_prob = non_free_prob + 0.1 * lidar_boost

            k = min(topk[i], non_free_prob.shape[1])
            indices = torch.topk(non_free_prob, k=k, dim=1)[1]

            query_coord_2x = batch_indexing(
                query_coord_2x, indices, layout='channel_last'
            )
            query_feat_2x = batch_indexing(
                query_feat_2x, indices, layout='channel_last'
            )
            seg_pred_2x = batch_indexing(
                seg_pred_2x, indices, layout='channel_last'
            )

            # Store with 3D shape [B, N, C/D]
            occ_preds.append((
                torch.div(query_coord_2x, interval // 2, rounding_mode='trunc').long().reshape(B, -1, 3),
                None,
                seg_pred_2x.reshape(B, -1, seg_pred_2x.shape[-1]) if seg_pred_2x is not None else None,
                query_feat_2x.reshape(B, -1, query_feat_2x.shape[-1]),
                interval // 2,
            ))

            query_coord = query_coord_2x.detach().reshape(B, -1, 3)
            query_feat = query_feat_2x.detach().reshape(B, -1, query_feat_2x.shape[-1])

        return occ_preds


class SparseVoxelDecoderLayerLidar(BaseModule):
    """
    Single decoder layer with 3D Rotary Position Encoding.

    Replaces the original learnable MLP position encoder with
    3D RoPE applied in the self-attention module.

    Args:
        embed_dims: Feature dimension.
        num_frames: Number of temporal frames.
        num_points: Sampling points per group.
        num_groups: Feature channel groups.
        num_levels: FPN feature levels.
        pc_range: Point cloud range.
        self_attn: Whether to use self-attention.
        rotary_pos_enc: Shared Rotary3DPositionEncoding instance.
    """

    def __init__(self,
                 embed_dims=None,
                 num_frames=None,
                 num_points=None,
                 num_groups=None,
                 num_levels=None,
                 pc_range=None,
                 self_attn=True,
                 rotary_pos_enc=None):
        super().__init__()

        self.rotary_pos_enc = rotary_pos_enc
        self.pc_range = pc_range

        # Self-attention with 3D RoPE
        if self_attn:
            self.self_attn = SparseBEVSelfAttention(
                embed_dims, num_heads=8, dropout=0.1,
                pc_range=pc_range, scale_adaptive=True
            )
            self.norm1 = nn.LayerNorm(embed_dims)
        else:
            self.self_attn = None

        # Cross-attention sampling (unchanged from original)
        self.sampling = SparseBEVSampling(
            embed_dims=embed_dims,
            num_frames=num_frames,
            num_groups=num_groups,
            num_points=num_points,
            num_levels=num_levels,
            pc_range=pc_range
        )
        self.mixing = AdaptiveMixing(
            in_dim=embed_dims,
            in_points=num_points * num_frames,
            n_groups=num_groups,
            out_points=num_points * num_frames * num_groups
        )
        self.ffn = FFN(embed_dims, feedforward_channels=embed_dims * 2, ffn_drop=0.1)

        self.norm2 = nn.LayerNorm(embed_dims)
        self.norm3 = nn.LayerNorm(embed_dims)

    @torch.no_grad()
    def init_weights(self):
        if self.self_attn is not None:
            self.self_attn.init_weights()
        self.sampling.init_weights()
        self.mixing.init_weights()
        self.ffn.init_weights()

    def forward(self, query_feat, query_bbox, mlvl_feats, img_metas):
        """
        Forward pass with 3D RoPE.

        Args:
            query_feat: [B, N, C] voxel query features.
            query_bbox: [B, N, 6] encoded voxel bounding boxes.
            mlvl_feats: Multi-level image features.
            img_metas: Image metadata.
        """
        # Apply 3D Rotary Position Encoding to query features
        # Normalize shapes (handle potential extra dims from fusion)
        if query_feat.dim() == 4:
            query_feat = query_feat.squeeze(1)
        if query_bbox.dim() == 4:
            query_bbox = query_bbox.squeeze(1)
        # Extract world coordinates from encoded bbox (first 3 dims are normalized xyz)
        query_coords_world = query_bbox[..., :3].clone()
        query_coords_world[..., 0] = (
            query_coords_world[..., 0] * (self.pc_range[3] - self.pc_range[0])
            + self.pc_range[0]
        )
        query_coords_world[..., 1] = (
            query_coords_world[..., 1] * (self.pc_range[4] - self.pc_range[1])
            + self.pc_range[1]
        )
        query_coords_world[..., 2] = (
            query_coords_world[..., 2] * (self.pc_range[5] - self.pc_range[2])
            + self.pc_range[2]
        )

        # Apply 3D RoPE as additive (rotated) position encoding
        query_pos = self.rotary_pos_enc(query_feat, query_coords_world)
        query_feat = query_feat + query_pos

        # Self-attention (unchanged)
        if self.self_attn is not None:
            query_feat = self.norm1(self.self_attn(query_bbox, query_feat))

        # Cross-attention sampling
        sampled_feat = self.sampling(query_bbox, query_feat, mlvl_feats, img_metas)
        query_feat = self.norm2(self.mixing(sampled_feat, query_feat))
        query_feat = self.norm3(self.ffn(query_feat))

        return query_feat
