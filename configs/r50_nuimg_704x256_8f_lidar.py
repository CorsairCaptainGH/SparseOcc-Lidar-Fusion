"""
Configuration for SparseOcc-Lidar on nuScenes dataset.

Camera + LiDAR fusion for 3D semantic occupancy prediction.
Based on the original SparseOCC config, with added LiDAR branch.
"""

dataset_type = 'NuSceneOccLidar'
dataset_root = 'data/nuscenes/'
occ_gt_root = 'data/nuscenes/openocc_v2'

# Point cloud range and occupancy grid
point_cloud_range = [-40, -40, -1.0, 40, 40, 5.4]
occ_size = [200, 200, 16]

img_norm_cfg = dict(
    mean=[123.675, 116.280, 103.530],
    std=[58.395, 57.120, 57.375],
    to_rgb=True
)

det_class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]

occ_class_names = [
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk',
    'terrain', 'manmade', 'vegetation', 'free'
]

# Enable both camera and LiDAR
input_modality = dict(
    use_lidar=True,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=False
)

_dim_ = 256
_num_points_ = 4
_num_groups_ = 4
_num_layers_ = 2
_num_frames_ = 8  # Restore: model expects this
_num_queries_ = 100
_topk_training_ = [4000, 16000, 64000]
_topk_testing_ = [2000, 8000, 32000]

# ---- LiDAR Configuration ----
lidar_encoder_type = 'conv3d'  # 'conv3d' or 'pointmlp'
fusion_type = 'concat_gated'   # 'concat_gated', 'gated', 'cross_attn', 'additive', 'concat'
query_init_source = 'lidar'     # 'lidar', 'camera', 'both'

model = dict(
    type='SparseOccLidar',
    data_aug=dict(
        img_color_aug=True,
        img_norm_cfg=img_norm_cfg,
        img_pad_cfg=dict(size_divisor=32)),
    use_mask_camera=False,
    img_backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN2d', requires_grad=True),
        norm_eval=True,
        style='pytorch',
        with_cp=True),
    img_neck=dict(
        type='FPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=_dim_,
        num_outs=4),
    pts_bbox_head=dict(
        type='SparseOccHeadLidar',
        class_names=occ_class_names,
        embed_dims=_dim_,
        occ_size=occ_size,
        pc_range=point_cloud_range,
        transformer=dict(
            type='SparseOccLidarTransformer',
            embed_dims=_dim_,
            num_layers=_num_layers_,
            num_frames=_num_frames_,
            num_points=_num_points_,
            num_groups=_num_groups_,
            num_queries=_num_queries_,
            num_levels=4,
            num_classes=len(occ_class_names),
            pc_range=point_cloud_range,
            occ_size=occ_size,
            topk_training=_topk_training_,
            topk_testing=_topk_testing_,
            lidar_encoder_type=lidar_encoder_type,
            fusion_type=fusion_type,
            query_init_source=query_init_source,
        ),
        loss_cfgs=dict(
            loss_mask2former=dict(
                type='Mask2FormerLoss',
                num_classes=len(occ_class_names),
                no_class_weight=0.1,
                loss_cls_weight=2.0,
                loss_mask_weight=5.0,
                loss_dice_weight=5.0,
            ),
            loss_geo_scal=dict(
                type='GeoScalLoss',
                num_classes=len(occ_class_names),
                loss_weight=1.0
            ),
            loss_sem_scal=dict(
                type='SemScalLoss',
                num_classes=len(occ_class_names),
                loss_weight=1.0
            )
        ),
    ),
)

# Image data augmentation
ida_aug_conf = {
    'resize_lim': (0.38, 0.55),
    'final_dim': (256, 704),
    'bot_pct_lim': (0.0, 0.0),
    'rot_lim': (0.0, 0.0),
    'H': 900, 'W': 1600,
    'rand_flip': True,
}

# BEV data augmentation
bda_aug_conf = dict(
    rot_lim=(-22.5, 22.5),
    scale_lim=(1., 1.),
    flip_dx_ratio=0.5,
    flip_dy_ratio=0.5
)

# Training pipeline (with resize, normalize, augmentation, and LiDAR)
train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=False, color_type='color'),
    dict(type='LoadOccGTFromFile', num_classes=len(occ_class_names)),
    dict(type='LoadLiDARPoints', num_features=5, min_distance=0.5, max_distance=50.0,
         use_sweeps=True, num_sweeps=10, data_root=dataset_root),
    dict(type='FormatLidarPoints', max_points_per_frame=200000),
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(type='RandomTransformImage', ida_aug_conf=ida_aug_conf, training=True),
    dict(type='NormalizeMultiviewImage', mean=img_norm_cfg['mean'], std=img_norm_cfg['std'], to_rgb=img_norm_cfg['to_rgb']),
    dict(type='PadMultiViewImage', size_divisor=32),
]

# Testing pipeline
test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=False, color_type='color'),
    dict(type='LoadOccGTFromFile', num_classes=len(occ_class_names)),
    dict(type='LoadLiDARPoints', num_features=5, min_distance=0.5, max_distance=50.0,
         use_sweeps=True, num_sweeps=10, data_root=dataset_root),
    dict(type='FormatLidarPoints', max_points_per_frame=200000),
    dict(type='RandomTransformImage', ida_aug_conf=ida_aug_conf, training=False),
    dict(type='NormalizeMultiviewImage', mean=img_norm_cfg['mean'], std=img_norm_cfg['std'], to_rgb=img_norm_cfg['to_rgb']),
    dict(type='PadMultiViewImage', size_divisor=32),
]

data = dict(
    workers_per_gpu=4,
    train=dict(
        type=dataset_type,
        data_root=dataset_root,
        occ_gt_root=occ_gt_root,
        ann_file='nuscenes_infos_train_occ.pkl',
        pipeline=train_pipeline,
        classes=det_class_names,
        modality=input_modality,
        test_mode=False,
        use_lidar_sweeps=True,
        num_lidar_sweeps=10,
    ),
    val=dict(
        type=dataset_type,
        data_root=dataset_root,
        occ_gt_root=occ_gt_root,
        ann_file='nuscenes_infos_val_occ.pkl',
        pipeline=test_pipeline,
        classes=det_class_names,
        modality=input_modality,
        test_mode=True,
        use_lidar_sweeps=True,
        num_lidar_sweeps=10,
    ),
    test=dict(
        type=dataset_type,
        data_root=dataset_root,
        occ_gt_root=occ_gt_root,
        ann_file='nuscenes_infos_test.pkl',
        pipeline=test_pipeline,
        classes=det_class_names,
        modality=input_modality,
        test_mode=True,
        use_lidar_sweeps=True,
        num_lidar_sweeps=10,
    ),
)

# Optimizer
optimizer = dict(
    type='AdamW',
    lr=5e-4,
    paramwise_cfg=dict(
        custom_keys={
            'img_backbone': dict(lr_mult=0.1),
            'sampling_offset': dict(lr_mult=0.1),
            'lidar_encoder': dict(lr_mult=1.0),  # LiDAR encoder gets full LR
        }),
    weight_decay=0.01
)
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))

lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=1.0 / 3,
    by_epoch=True,
    step=[22, 24],
    gamma=0.2
)
total_epochs = 24
batch_size = 1  # Reduced for debugging

# Pretrained weights (camera backbone only)
load_from = None
revise_keys = None

resume_from = None

checkpoint_config = dict(interval=1, max_keep_ckpts=1)

log_config = dict(
    interval=1,
    hooks=[
        dict(type='MyTextLoggerHook', interval=1, reset_flag=True),
        dict(type='MyTensorboardLoggerHook', interval=500, reset_flag=True)
    ]
)

eval_config = dict(interval=total_epochs)

debug = False

# Experiment notes
experiment_name = 'SparseOcc-Lidar'
experiment_notes = (
    f"Camera + LiDAR fusion for 3D occupancy prediction.\n"
    f"LiDAR Encoder: {lidar_encoder_type}\n"
    f"Fusion: {fusion_type}\n"
    f"Query Init: {query_init_source}\n"
)
