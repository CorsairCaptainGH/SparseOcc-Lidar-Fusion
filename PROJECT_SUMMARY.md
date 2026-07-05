# SparseOcc-Lidar 项目完整总结

## 一、项目概述

基于 [SparseOCC](https://github.com/synsin0/SparseOcc) 扩展的 Camera + LiDAR 融合 3D 语义占用预测项目。在原始 camera-only 基础上引入 LiDAR 点云数据，通过多模态体素级融合提高预测精度。

**当前状态**：
- 代码可以跑通（Forward + Backward 无报错）
- LiDAR 融合链路正常工作
- 训练 Loss 停在 ~20.87（7 个 epoch 不变）
- Camera-only 模式 Loss ~55-60
- 尚未验证 LiDAR 融合是否真正带来了精度提升

---

## 二、环境

| 组件 | 版本 |
|------|------|
| Python | 3.11 |
| PyTorch | 2.10.0+cu130 |
| CUDA | 13.0 |
| GPU | NVIDIA RTX 5090 (32GB, sm_120 Blackwell) |
| mmengine | 0.10.7 |
| mmcv | 2.1.0 |
| mmdet | 3.3.0 |
| mmdet3d | 1.4.0 |
| 虚拟环境 | conda env `deim` |

注意：SparseOCC 原始代码基于 mmcv 1.x / mmdet 2.x API。项目通过 `compat_mm.py` 兼容层适配到 mmcv 2.x / mmdet 3.x。

---

## 三、项目文件结构

```
SparseOcc-Lidar/
├── configs/
│   └── r50_nuimg_704x256_8f_lidar.py    # 训练配置
├── models/
│   ├── sparseocc_lidar.py               # 主检测器（继承 MVXTwoStageDetector）
│   ├── sparseocc_head.py                # 占用预测 head
│   ├── sparseocc_transformer_lidar.py   # Transformer（含 LiDAR encoder + MaskFormer decoder）
│   ├── sparse_voxel_decoder_lidar.py    # 稀疏体素解码器（含融合 + RoPE + query init）
│   ├── lidar_encoder.py                 # LiDAR 体素编码器（BEVFusion 风格 3D 稀疏卷积）
│   ├── voxel_fusion.py                  # Camera-LiDAR 体素融合模块
│   ├── rotary_3d_pos_enc.py            # 3D 旋转位置编码
│   ├── query_init.py                    # RTDETR 风格 query 初始化
│   ├── sparsebev_transformer.py         # [共享] SparseBEV transformer 模块
│   ├── sparsebev_sampling.py           # [共享] 3D→2D 采样
│   ├── checkpoint.py                    # [共享] 梯度检查点
│   ├── utils.py                         # [共享] 工具函数
│   ├── loss_utils.py                    # [共享] 损失函数
│   ├── matcher.py                       # [共享] Hungarian 匹配器
│   └── bbox/utils.py                    # [共享] 边界框编解码
├── loaders/
│   ├── nuscenes_occ_dataset_lidar.py    # nuScenes 数据集加载器（含 LiDAR）
│   ├── lidar_loading.py                 # LiDAR 点云加载工具
│   ├── builder.py                       # DataLoader 构建器
│   └── pipelines/
│       ├── loading.py                   # 数据加载 pipeline（LoadMultiViewImage, LoadOccGT, LoadLiDARPoints, FormatLidarPoints）
│       └── transforms.py               # 数据变换（Resize, Normalize, PhotoMetricDistortion）
├── train_lidar.py                       # 训练入口
├── val_lidar.py                         # 验证入口
├── compat_mm.py                         # mmcv 1.x→2.x / mmdet 2.x→3.x 兼容层
├── run_train.sh                         # 启动训练脚本
└── verify_env.py                        # 环境验证脚本
```

**关键**：原始 SparseOCC 共享模块（`sparsebev_transformer.py`, `sparsebev_sampling.py`, `loss_utils.py`, `matcher.py`, `checkpoint.py`, `utils.py`, `bbox/utils.py`）在本地 `models/` 目录下均有副本，不依赖 SparseOCC 仓库。

---

## 四、数据集结构

### 4.1 数据集根目录

```
data/nuscenes/
├── nuscenes_infos_train_occ.pkl      # 训练集 pkl（374 MB，28130 条样本）
├── nuscenes_infos_val_occ.pkl        # 验证集 pkl（77 MB）
├── nuscenes_infos_train.pkl          # 原始检测训练 pkl
├── nuscenes_infos_val.pkl            # 原始检测验证 pkl
├── nuscenes_mini_infos_train.pkl     # Mini 训练 pkl
├── nuscenes_mini_infos_val.pkl       # Mini 验证 pkl
├── samples/                           # 关键帧数据
│   ├── CAM_FRONT/                     # 6 个相机（FRONT, FRONT_RIGHT, FRONT_LEFT, BACK, BACK_LEFT, BACK_RIGHT）
│   ├── CAM_FRONT_RIGHT/
│   ├── CAM_FRONT_LEFT/
│   ├── CAM_BACK/
│   ├── CAM_BACK_LEFT/
│   ├── CAM_BACK_RIGHT/
│   └── LIDAR_TOP/                     # 34149 个 .pcd.bin 文件
├── sweeps/                            # 扫描帧（10 个历史帧/样本，mean=9.7）
│   ├── CAM_FRONT/
│   └── ...（6 相机 + LIDAR_TOP）
├── openocc_v2/                        # 占用预测 GT 标签
│   ├── OpenDriveLab___CVPR24-Occ-Flow-Challenge/  # 元数据
│   └── scene-XXXX/                    # 场景目录（700 个训练场景）
│       └── {token}/                   # 每个样本一个子目录
│           └── labels.npz             # GT 标签
├── maps/                              # nuScenes 地图
├── v1.0-trainval/                     # nuScenes 标注
└── v1.0-test/                         # nuScenes 测试标注
```

### 4.2 PKL 文件格式

```python
# nuscenes_infos_train_occ.pkl 每条样本包含：
{
    'token': str,                    # 样本唯一标识（UUID 格式，如 'e93e98b63d3b40209056d129dc53ceee'）
    'timestamp': int,                # 时间戳（微秒）
    'lidar_path': str,               # LiDAR 点云文件路径（相对路径，如 './data/nuscenes/samples/LIDAR_TOP/n015-...pcd.bin'）
    'occ_path': str,                 # 占用 GT 标签路径（如 'data/nuscenes/openocc_v2/scene-0001/{token}/labels.npz'）
    'lidar2ego_translation': [3],    # LiDAR→Ego 平移（float32）
    'lidar2ego_rotation': [4],       # LiDAR→Ego 旋转（四元数）
    'ego2global_translation': [3],   # Ego→Global 平移
    'ego2global_rotation': [4],      # Ego→Global 旋转
    'num_lidar_pts': [int],          # LiDAR 点数（每个雷达通道）
    'sweeps': list,                  # 历史扫瞄帧列表（0-10 个，mean=9.7）
    'cams': {                        # 6 相机数据
        'CAM_FRONT': {
            'data_path': str,        # 图片路径
            'cam_intrinsic': (3,3),  # 相机内参矩阵
            'sensor2lidar_rotation': (3,3),    # 传感器→LiDAR 旋转矩阵
            'sensor2lidar_translation': (3,),  # 传感器→LiDAR 平移
            'sensor2ego_translation': (3,),
            'sensor2ego_rotation': (4,),
            'timestamp': int,
        },
        'CAM_FRONT_RIGHT': {...},
        'CAM_FRONT_LEFT': {...},
        'CAM_BACK': {...},
        'CAM_BACK_LEFT': {...},
        'CAM_BACK_RIGHT': {...},
    },
    'gt_boxes': array,               # 3D 检测框（原始 nuScenes 标注）
    'gt_names': list,                # 类别名
    'gt_velocity': array,            # 速度
    'num_radar_pts': [int],          # 雷达点数
    'valid_flag': bool,              # 是否有效
}
```

### 4.3 占用预测 GT 标签格式

```python
# labels.npz 文件结构（每个样本一个，路径：openocc_v2/scene-XXXX/{token}/labels.npz）
{
    'semantics': ndarray,   # shape (200, 200, 16), dtype=int32
                            # 每个体素的语义类别 ID（0-17）
                            # categories: others(0), barrier(1), bicycle(2), bus(3), car(4),
                            #   construction_vehicle(5), motorcycle(6), pedestrian(7),
                            #   traffic_cone(8), trailer(9), truck(10),
                            #   driveable_surface(11), other_flat(12), sidewalk(13),
                            #   terrain(14), manmade(15), vegetation(16), free(17)

    'instances': ndarray,   # shape (200, 200, 16), dtype=uint8
                            # 实例 ID（255=背景/空，0-N=实例编号）

    'flow': ndarray,        # shape (200, 200, 16, 2), dtype=float32
                            # 光流向量（训练中未使用）
}
```

**类别分布（前 500 帧统计，320M 体素）**：

| 类别 | 占比 | 类别 | 占比 |
|------|------|------|------|
| vegetation(16) | 89.91% | truck(10) | 2.27% |
| manmade(15) | 2.81% | terrain(14) | 1.90% |
| sidewalk(13) | 1.79% | other_flat(12) | 0.77% |
| barrier(1) | 0.17% | 其他 11 类 | <0.3% |

**严重类别不均衡**：vegetation 占 90%，多数动态类别 < 0.2%。

**实例统计**：每帧 7-92 个实例，均值 27.9。

### 4.4 LiDAR 点云格式

```python
# .pcd.bin 文件（pcd 格式的二进制文件）
# 每个文件约 2-3 万点
# 使用 nuscenes-devkit 的 LidarPointCloud.from_file() 加载

points = pc.points.T  # shape (N, 4), 列: [x, y, z, intensity]
# x range: ~[-50, 50] 米
# y range: ~[-50, 50] 米
# z range: ~[-5, 5] 米
# intensity range: [0, 1]（归一化）

# 模型使用时扩展为 5 维：(x, y, z, intensity, time_lag)
# time_lag: 关键帧=0, sweep 帧根据时间间隔计算
```

### 4.5 相机图像格式

```python
# .jpg 文件，原始分辨率 900×1600
# pipeline 处理后 resize 到 256×704
# 6 相机 × 8 时间帧 = 48 张图/样本
# 经过 NormalizeMultiviewImage（mean=[123.675, 116.280, 103.530], std=[58.395, 57.120, 57.375]）
```

### 4.6 体素网格参数

```
体素范围 (point_cloud_range): [-40, -40, -1.0, 40, 40, 5.4]
体素尺寸 (occ_size): [200, 200, 16]
体素分辨率: 0.4m × 0.4m × 0.4m
总网格: 200 × 200 × 16 = 640,000 个体素
```

---

## 五、模型架构

### 5.1 整体结构

```
SparseOccLidar (继承 MVXTwoStageDetector)
├── img_backbone: ResNet50 (with_cp=True, frozen_stages=1)
├── img_neck: FPN (256→256×4)
├── pts_bbox_head: SparseOccHeadLidar
│   └── transformer: SparseOccLidarTransformer
│       ├── lidar_encoder: LidarEncoder (3.81M params)
│       ├── voxel_decoder: SparseVoxelDecoderLidar
│       │   ├── rotary_pos_enc: Rotary3DPositionEncoding (3D RoPE)
│       │   ├── query_init: RTDETRQueryInit (LiDAR 打分选 top-100)
│       │   ├── decoder_layers[0-2]: SparseVoxelDecoderLayerLidar
│       │   └── fusion_layers[0-2]: VoxelFusion (concat_gated)
│       └── decoder: MaskFormerOccDecoder
│           ├── query_feat: Embedding(100, 256)
│           ├── query_pos: Embedding(100, 256)
│           └── decoder_layer: MaskFormerOccDecoderLayer
│               ├── self_attn: MaskFormerSelfAttention
│               ├── sampling: MaskFormerSampling
│               └── mixing: AdaptiveMixing
└── (另外 pts_backbone/neck = img_backbone/neck 的副本)
总参数量: 170.4M（可训练）
```

### 5.2 LiDAR 处理链路

```
LiDAR 点云 [N, 5] (x, y, z, intensity, time_lag)
    ↓
LidarEncoder (BEVFusion 风格)
    ├── DynamicVoxelizer: 点云→体素化（动态体素）
    ├── 3D Sparse Conv (VoxelResBackBone8x)
    └── 输出: dense voxel features [B, 256, 200, 200, 16]
    ↓
SparseVoxelDecoderLidar
    ├── Query Init: 在 coarsest grid (25×25×2=1250) 提取 LiDAR 特征
    │   └── VoxelQueryScorer 打分 → Top-100 选择
    ├── Layer 0 (interval=8→4):
    │   ├── 提取 LiDAR 特征 @ query positions
    │   ├── VoxelFusion(concat_gated): gate*proj(concat(cam,lidar)) + (1-gate)*cam
    │   ├── DecoderLayer (Self-Attn w/ 3D RoPE + Cross-Attn Sampling)
    │   ├── Upsample 2× (1→8 sub-voxels)
    │   └── Top-K sparsification (k=4000, + LiDAR boost)
    ├── Layer 1 (interval=4→2): 同上
    └── Layer 2 (interval=2→1): 同上
    ↓
MaskFormerOccDecoder: 实例分割 + 分类
```

### 5.3 VoxelFusion 融合策略

```python
# concat_gated（当前使用）:
combined = concat(cam_feat, lidar_feat)     # [B, N, 512]
proj = Linear(512→256) + LayerNorm + ReLU   # 融合特征
gate = Sigmoid(Linear(512→256))             # 逐体素门控
fused = gate * proj + (1-gate) * cam_feat   # 加权组合

# 仅在 cam_feat 和 lidar_feat 通道数相同时执行融合
# 如果不匹配（upsample 后通道数变化），跳过融合
```

### 5.4 3D Rotary Position Encoding

- 将 RoPE 扩展到 3D：embed_dims 分成 3 组 (x, y, z)
- 每组由对应轴的位置旋转
- 通过 `Rotary3DMultiheadAttention` 集成到 self-attention
- 替换了原始 SparseOCC 的可学习 MLP 位置编码

---

## 六、训练配置

### 6.1 超参数

```
batch_size: 1 (单 GPU)
max_epochs: 24
optimizer: AdamW, lr=5e-4
weight_decay: 0.01
grad_clip: max_norm=35
lr_schedule: step (warmup=500iters, steps=[22,24], gamma=0.2)
backbone_lr_mult: 0.1 (10× smaller than head)
lidar_encoder_lr_mult: 1.0 (full LR)
mixed_precision: torch.amp autocast (FP16)
gradient_checkpointing: True (ResNet backbone)
```

### 6.2 损失函数

```
loss_mask2former: Mask2FormerLoss (classification + mask + dice)
    ├── loss_cls: NativeFocalLoss (γ=2.0, α=0.25, weight=2.0)
    ├── loss_mask: sigmoid_ce_loss (weight=5.0)
    └── loss_dice: dice_loss (weight=5.0)
loss_geo_scal: GeoScalLoss (weight=1.0)  # 几何可扩展性损失
loss_sem_scal: SemScalLoss (weight=1.0)   # 语义可扩展性损失
```

### 6.3 Data Pipeline

```
LoadMultiViewImageFromFiles  → 加载 6 相机图片（当前帧）
LoadOccGTFromFile            → 加载语义/实例 GT
LoadLiDARPoints              → 加载 LiDAR 点云（关键帧 + 10 sweep 帧）
FormatLidarPoints            → 合并点云为 [N, 5] tensor
PhotoMetricDistortion        → 色彩增强
RandomTransformImage         → Resize（900×1600→256×704）+ 随机翻转
NormalizeMultiviewImage      → 归一化（ImageNet 均值/标准差）
PadMultiViewImage            → Pad 到 32 整除
```

---

## 七、当前问题分析

### 7.1 Loss 停滞

| Epoch | Avg Loss |
|-------|----------|
| 1 | 20.8668 |
| 2 | 20.8670 |
| 3 | 20.8680 |
| 4 | 20.8666 |
| 5 | 20.8679 |
| 6 | 20.8664 |
| 7 | ~20.87 |

**Loss 完全不变，7 个 epoch 零下降。**

### 7.2 Loss 分布（单样本）

| 损失类型 | 值 | 占比 |
|----------|------|------|
| Semantic CE ×3 | ~2.7-2.9/层 = ~8.5 | 40% |
| Semantic Scal ×3 | ~2.7-2.9/层 = ~8.5 | 40% |
| Semantic Lovasz ×3 | ~0.94/层 = ~2.8 | 13% |
| Geo/Scal ×3 | ~0.04-0.06/层 = ~0.15 | <1% |
| Mask ×3 | ~0.01-0.03/层 = ~0.07 | <1% |
| Dice ×3 | ~0.007-0.013/层 = ~0.03 | <1% |
| Class ×3 | ~0.68-0.72/层 = ~2.1 | 10% |
| **Total** | **~22.2** | |

**关键发现**：
- **89% 的 loss 来自 semantic 损失**（CE + Scal + Lovasz）
- **CE = 2.7-2.9 ≈ -ln(1/18) = 2.89**（随机预测！）
- Semantic Scal = CE 完全相同（可能是 bug，或者两者本质计算相同）
- Mask/Dice/Class 损失数值上合理（非随机）

### 7.3 可能原因

1. **ResNet backbone 未加载预训练权重**（`load_from = None`）
   - ImageNet pretrained backbone 对收敛至关重要
   - 没有预训练，170M 参数从头训练几乎不可能收敛

2. **严重类别不均衡**（vegetation 90%，动态类别 < 0.2%）
   - 模型可能只学会预测 vegetation

3. **Batch size = 1**
   - 梯度噪声极大，BN 层效果差

4. **num_frames = 8 但 pipeline 只加载 1 帧**
   - pipeline 未使用 `LoadMultiViewImageFromMultiSweeps`
   - 只用当前帧复制 8 次（完全冗余的时间信息）

5. **lr=5e-4 可能不合适**
   - 对 170M 参数模型可能偏高

6. **Semantic CE 和 Scal 数值完全相同**
   - 可能 `SemScalLoss` 有 bug（重复计算了 CE）

---

## 八、环境变量

```bash
conda activate deim
PYTORCH_ALLOC_CONF=expandable_segments:True
cd /home/cyb/projects/Learning/SparseOcc-Lidar
python train_lidar.py --config configs/r50_nuimg_704x256_8f_lidar.py
```

训练日志：`outputs/SparseOcc-Lidar/run_0704/train.log`

---

## 九、版本历史

Git commit `73b574f`：所有修复后的工作版本（Loss ~20，但不下降）

主要修复：
- LiDAR 数据加载 pipeline
- 4D tensor shape 修复（reshape 强制 3D）
- num_queries=1250→100（防止 OOM）
- PyTorch 原生 FocalLoss（替换 mmcv CUDA op）
- mmdet 3.x API 兼容层
