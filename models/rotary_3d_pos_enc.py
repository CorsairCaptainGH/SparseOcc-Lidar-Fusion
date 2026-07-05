"""
3D Rotary Position Encoding for SparseOcc-Lidar.

Extends standard RoPE (Rotary Position Embedding) to 3D spatial coordinates.
The embedding dimension is split into 3 groups, each rotated according to
one spatial axis (x, y, z). This replaces the learnable MLP-based position
encoding with a parameter-free spatial encoding that naturally captures
relative position differences.

Reference: RoFormer (Su et al., 2021) extended to 3D.
"""

import torch
import torch.nn as nn
import math


class Rotary3DPositionEncoding(nn.Module):
    """
    3D Rotary Position Encoding.

    Splits the feature dimension into 3 groups (for x, y, z axes).
    Each group applies standard 2D rotary encoding using the corresponding
    spatial coordinate as the position index.

    Args:
        embed_dims: Feature dimension (must be divisible by 6 for 3-axis * 2).
        pc_range: Point cloud range [x_min, y_min, z_min, x_max, y_max, z_max].
        voxel_size: Voxel size in meters (default 0.4).
        base: Base frequency for the rotary encoding (default 10000.0).
    """

    def __init__(
        self,
        embed_dims: int = 256,
        pc_range: list = None,
        voxel_size: float = 0.4,
        base: float = 10000.0,
    ):
        super().__init__()
        self.embed_dims = embed_dims
        self.pc_range = pc_range or [-40, -40, -1.0, 40, 40, 5.4]
        self.voxel_size = voxel_size
        self.base = base

        # Each axis gets even number of dims; pad to make embed_dims divisible by 6
        self.dims_per_axis = (embed_dims // 3) // 2 * 2  # force even
        self.effective_dims = self.dims_per_axis * 3
        self.pad_dims = embed_dims - self.effective_dims

        # Precompute frequency bands for each axis
        self._init_freqs()

    def _init_freqs(self):
        """Initialize frequency bands for rotary encoding."""
        dim_range = torch.arange(0, self.dims_per_axis, 2).float()
        freqs = 1.0 / (self.base ** (dim_range / self.dims_per_axis))
        self.register_buffer('freqs', freqs, persistent=False)

    def _get_rotary_embeds(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Compute rotary embeddings (cos, sin) for 3D coordinates.

        Args:
            coords: [B, N, 3] coordinates in world space (meters).

        Returns:
            cos_emb: [B, N, embed_dims] cosine components.
            sin_emb: [B, N, embed_dims] sine components.
        """
        # Handle both [B, N, 3] and [B, 1, N, 3] shapes
        if coords.dim() == 4:
            coords = coords.squeeze(1)
        B, N, _ = coords.shape
        device = coords.device

        # Normalize coordinates by voxel size to get discrete positions
        # coords are in meters within pc_range
        coords_norm = coords.clone()
        coords_norm[..., 0] = (coords[..., 0] - self.pc_range[0]) / self.voxel_size
        coords_norm[..., 1] = (coords[..., 1] - self.pc_range[1]) / self.voxel_size
        coords_norm[..., 2] = (coords[..., 2] - self.pc_range[2]) / self.voxel_size

        cos_embs = []
        sin_embs = []

        for axis in range(3):
            # [B, N, 1] * [dims_per_axis//2] -> [B, N, dims_per_axis//2]
            theta = coords_norm[..., axis:axis + 1] * self.freqs[None, None, :]

            cos_axis = torch.cos(theta).repeat_interleave(2, dim=-1)  # [B, N, dims_per_axis]
            sin_axis = torch.sin(theta).repeat_interleave(2, dim=-1)

            cos_embs.append(cos_axis)
            sin_embs.append(sin_axis)

        cos_emb = torch.cat(cos_embs, dim=-1)  # [B, N, embed_dims]
        sin_emb = torch.cat(sin_embs, dim=-1)

        return cos_emb, sin_emb

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """
        Apply 3D rotary position encoding to features.

        Args:
            x: [B, N, C] input features.
            coords: [B, N, 3] 3D coordinates in world space.

        Returns:
            Position-rotated features [B, N, C].
        """
        cos_emb, sin_emb = self._get_rotary_embeds(coords)

        # Split x: effective part gets rotary, padding is passed through
        x_eff = x[..., :self.effective_dims]
        x_pad = x[..., self.effective_dims:] if self.pad_dims > 0 else None

        # Apply rotary: x_rot = x * cos + rotate_half(x) * sin
        x_rotated = x_eff * cos_emb + self._rotate_half(x_eff) * sin_emb

        if x_pad is not None:
            x_rotated = torch.cat([x_rotated, x_pad], dim=-1)

        return x_rotated

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        """Rotate half the hidden dims of the input."""
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        x_rot = torch.stack((-x2, x1), dim=-1)
        x_rot = x_rot.flatten(-2)
        return x_rot

    def apply_rotary_to_qk(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        q_coords: torch.Tensor,
        k_coords: torch.Tensor,
    ) -> tuple:
        """
        Apply rotary encoding to query and key tensors for attention.

        Args:
            q: [B, N_q, C] query features.
            k: [B, N_k, C] key features.
            q_coords: [B, N_q, 3] query coordinates.
            k_coords: [B, N_k, 3] key coordinates.

        Returns:
            (q_rot, k_rot): rotary-encoded query and key.
        """
        q_cos, q_sin = self._get_rotary_embeds(q_coords)
        k_cos, k_sin = self._get_rotary_embeds(k_coords)

        q_rot = q * q_cos + self._rotate_half(q) * q_sin
        k_rot = k * k_cos + self._rotate_half(k) * k_sin

        return q_rot, k_rot


class Rotary3DMultiheadAttention(nn.Module):
    """
    Multi-head attention with 3D rotary position encoding.

    Wraps standard multi-head attention and applies 3D RoPE to Q and K
    before the attention computation.

    Args:
        embed_dims: Total feature dimension.
        num_heads: Number of attention heads.
        pc_range: Point cloud range.
        voxel_size: Voxel size in meters.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        embed_dims: int = 256,
        num_heads: int = 8,
        pc_range: list = None,
        voxel_size: float = 0.4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.head_dim = embed_dims // num_heads
        assert self.head_dim * num_heads == embed_dims

        self.rotary = Rotary3DPositionEncoding(
            embed_dims=embed_dims,
            pc_range=pc_range,
            voxel_size=voxel_size,
        )

        self.q_proj = nn.Linear(embed_dims, embed_dims)
        self.k_proj = nn.Linear(embed_dims, embed_dims)
        self.v_proj = nn.Linear(embed_dims, embed_dims)
        self.out_proj = nn.Linear(embed_dims, embed_dims)

        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor = None,
        value: torch.Tensor = None,
        q_coords: torch.Tensor = None,
        k_coords: torch.Tensor = None,
        attn_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Forward pass with 3D RoPE.

        Args:
            query: [B, N_q, C] query.
            key: [B, N_k, C] key (defaults to query for self-attention).
            value: [B, N_k, C] value (defaults to key).
            q_coords: [B, N_q, 3] query 3D coordinates.
            k_coords: [B, N_k, 3] key 3D coordinates.
            attn_mask: Optional attention mask.

        Returns:
            Output features [B, N_q, C].
        """
        if key is None:
            key = query
        if value is None:
            value = key
        if k_coords is None:
            k_coords = q_coords

        B, N_q, _ = query.shape
        N_k = key.shape[1]

        # Project
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        # Reshape to multi-head: [B, N, heads, head_dim]
        q = q.view(B, N_q, self.num_heads, self.head_dim)
        k = k.view(B, N_k, self.num_heads, self.head_dim)
        v = v.view(B, N_k, self.num_heads, self.head_dim)

        # Apply 3D RoPE to Q and K
        if q_coords is not None:
            # Expand coords per head
            q_coords_exp = q_coords
            k_coords_exp = k_coords

            # Apply rotary per head
            q_cos, q_sin = self.rotary._get_rotary_embeds(q_coords_exp)
            k_cos, k_sin = self.rotary._get_rotary_embeds(k_coords_exp)

            # Reshape cos/sin to [B, N, 1, head_dim] for broadcasting
            q_cos = q_cos.view(B, N_q, 1, self.embed_dims)
            q_sin = q_sin.view(B, N_q, 1, self.embed_dims)
            k_cos = k_cos.view(B, N_k, 1, self.embed_dims)
            k_sin = k_sin.view(B, N_k, 1, self.embed_dims)

            # Per-head reshape
            def reshape_for_heads(emb):
                return emb.view(B, -1, self.num_heads, self.head_dim)

            q_cos = reshape_for_heads(q_cos.squeeze(2) if q_cos.size(2) == 1 else q_cos)
            q_sin = reshape_for_heads(q_sin.squeeze(2) if q_sin.size(2) == 1 else q_sin)
            k_cos = reshape_for_heads(k_cos.squeeze(2) if k_cos.size(2) == 1 else k_cos)
            k_sin = reshape_for_heads(k_sin.squeeze(2) if k_sin.size(2) == 1 else k_sin)

            # Apply rotation
            def rotate_half(x):
                x1, x2 = x[..., ::2], x[..., 1::2]
                return torch.cat([-x2, x1], dim=-1)

            q = q * q_cos + rotate_half(q) * q_sin
            k = k * k_cos + rotate_half(k) * k_sin

        # Compute attention: [B, heads, N_q, N_k]
        q = q.transpose(1, 2)  # [B, heads, N_q, head_dim]
        k = k.transpose(1, 2)  # [B, heads, N_k, head_dim]
        v = v.transpose(1, 2)  # [B, heads, N_k, head_dim]

        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if attn_mask is not None:
            attn_weights = attn_weights + attn_mask

        attn_weights = torch.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        out = torch.matmul(attn_weights, v)  # [B, heads, N_q, head_dim]
        out = out.transpose(1, 2).contiguous().view(B, N_q, -1)
        out = self.out_proj(out)

        return out
