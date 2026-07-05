# SparseOcc-Lidar

**Camera + LiDAR Fusion for 3D Semantic Occupancy Prediction**

This project extends [SparseOCC](https://github.com/synsin0/SparseOcc) to incorporate LiDAR point cloud data through multi-modal fusion, improving 3D semantic occupancy prediction accuracy.

## Key Modifications

### 1. LiDAR Voxelization (ref BEVFusion)
- **Module**: `models/lidar_encoder.py`
- Dynamic voxelization of LiDAR point clouds using the BEVFusion approach
- Lightweight 3D CNN encoder-decoder (`LidarEncoder`) processes voxelized points into dense voxel features
- Alternative PointMLP-based encoder (`LidarVoxelFeatureExtractor`) for efficiency
- Voxel features align with camera occupancy grid [200, 200, 16]

### 2. Camera-LiDAR Voxel Fusion (ref BEVFusion, voxel-level)
- **Module**: `models/voxel_fusion.py`
- Supports multiple fusion strategies: `concat_gated`, `gated`, `cross_attn`, `additive`, `concat`
- Default `concat_gated`: concatenate features → project → gate with sigmoid → combine
- Fuses at voxel level (3D) rather than BEV level (2D)
- Also includes `DenseVoxelFusion` for full-volume 3D conv-based fusion

### 3. 3D Rotary Position Encoding
- **Module**: `models/rotary_3d_pos_enc.py`
- Extends RoPE to 3D spatial coordinates
- Embedding dimension split into 3 groups (x, y, z), each rotated by the corresponding axis position
- Includes `Rotary3DMultiheadAttention` for applying 3D RoPE in attention computations
- Replaces the original learnable MLP position encoder

### 4. RTDETR-style Query Initialization
- **Module**: `models/query_init.py`
- Voxel query initialization from LiDAR/camera features instead of random/zero init
- Scores voxel positions using learned occupancy confidence head
- Top-K selection by predicted score (RTDETR-style uncertainty-minimal selection)
- Uses encoder features at selected positions as initial query content vectors

### 5. nuScenes Dataset with LiDAR
- **Module**: `loaders/nuscenes_occ_dataset_lidar.py`
- `NuSceneOccLidar` extends `NuSceneOcc` with LiDAR point cloud loading
- Loads keyframe and sweep LiDAR data
- `loaders/pipelines/loading.py` contains `LoadLiDARPoints` and `FormatLidarPoints` pipeline stages

## Project Structure

```
SparseOcc-Lidar/
├── configs/
│   └── r50_nuimg_704x256_8f_lidar.py    # Training config with LiDAR
├── models/
│   ├── __init__.py                        # Module exports
│   ├── sparseocc_lidar.py                 # Main SparseOccLidar detector
│   ├── sparseocc_transformer_lidar.py     # Transformer with LiDAR fusion
│   ├── sparse_voxel_decoder_lidar.py      # Voxel decoder with fusion + RoPE
│   ├── sparseocc_head.py                  # Occupancy head with LiDAR
│   ├── lidar_encoder.py                   # LiDAR → voxel features (BEVFusion-style)
│   ├── voxel_fusion.py                    # Camera-LiDAR voxel fusion
│   ├── rotary_3d_pos_enc.py              # 3D Rotary Position Encoding
│   ├── query_init.py                      # RTDETR-style query initialization
│   ├── sparsebev_transformer.py           # [shared] SparseBEV transformer blocks
│   ├── sparsebev_sampling.py              # [shared] 3D→2D sampling
│   ├── checkpoint.py                      # [shared] Gradient checkpointing
│   ├── utils.py                           # [shared] Utility functions
│   ├── loss_utils.py                      # [shared] Loss functions
│   ├── matcher.py                         # [shared] Hungarian matcher
│   ├── bbox/
│   │   └── utils.py                       # [shared] Bounding box encoding
│   └── csrc/                              # [shared] CUDA custom ops
├── loaders/
│   ├── nuscenes_occ_dataset_lidar.py      # nuScenes dataset with LiDAR
│   ├── lidar_loading.py                   # LiDAR data loading utilities
│   ├── pipelines/
│   │   ├── loading.py                     # Data loading pipelines
│   │   └── transforms.py                  # Data transforms
│   ├── builder.py                         # DataLoader builder
│   ├── ego_pose_dataset.py                # Ego pose dataset
│   ├── ray_metrics.py                     # Ray-based evaluation
│   └── ray_pq.py                          # Ray-based panoptic quality
├── train_lidar.py                         # Training entry point
├── val_lidar.py                           # Validation entry point
└── utils.py                               # Logging utilities
```

## Usage

### Training

```bash
# Single GPU
python train_lidar.py --config configs/r50_nuimg_704x256_8f_lidar.py

# Multi-GPU (4 GPUs)
python -m torch.distributed.launch --nproc_per_node=4 train_lidar.py \
    --config configs/r50_nuimg_704x256_8f_lidar.py
```

### Validation

```bash
python val_lidar.py \
    --config configs/r50_nuimg_704x256_8f_lidar.py \
    --checkpoint outputs/SparseOcc-Lidar/run_name/epoch_24.pth
```

## Configuration

Key configuration parameters in `configs/r50_nuimg_704x256_8f_lidar.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lidar_encoder_type` | `conv3d` | LiDAR encoder: `conv3d` or `pointmlp` |
| `fusion_type` | `concat_gated` | Voxel fusion: `concat_gated`, `gated`, `cross_attn`, `additive`, `concat` |
| `query_init_source` | `lidar` | Query init source: `lidar`, `camera`, `both` |
| `point_cloud_range` | `[-40,-40,-1,40,40,5.4]` | 3D volume extent (m) |
| `occ_size` | `[200, 200, 16]` | Voxel grid dimensions |
| `num_frames` | 8 | Temporal camera frames |
| `embed_dims` | 256 | Feature dimension |

## Architecture Overview

```
Camera Images (B, T*6, 3, H, W)          LiDAR Points (B, N_max, 5)
        |                                         |
  ResNet-50 + FPN                              LidarEncoder
        |                                    (BEVFusion-style)
  Multi-scale Camera Features              LiDAR Voxel Features
  [B, TN, 256, H_l, W_l]                  [B, 256, 200, 200, 16]
        |                                         |
        +------------ RTDETR Query Init <---------+  (score + top-K)
        |                                         |
        +------------- Voxel Fusion <-------------+  (concat_gated)
        |                                         |
  SparseVoxelDecoderLidar (3 layers, coarse-to-fine)
        |  - 3D Rotary Position Encoding
        |  - Self/Cross Attention
        |  - LiDAR-guided sparsification
        |
  MaskFormer Decoder (2 layers)
        |
  Occupancy Prediction [B, CLS, 200, 200, 16]
```

## Dependencies

- Python 3.8+
- PyTorch 1.10+
- MMDetection 2.x
- MMDetection3D 1.0+
- MMCV
- nuScenes devkit
- SparseOCC (for shared modules at `/home/cyb/projects/Learning/SparseOCC/SparseOcc-main/`)

## References

- [BEVFusion](https://github.com/mit-han-lab/bevfusion) - Multi-Task Multi-Sensor Fusion with Unified BEV Representation
- [RTDETR](https://github.com/lyuwenyu/RT-DETR) - DETRs Beat YOLOs on Real-time Object Detection
- [SparseOCC](https://github.com/synsin0/SparseOcc) - Sparse 3D Occupancy Prediction
- [RoPE](https://arxiv.org/abs/2104.09864) - Rotary Position Embedding
