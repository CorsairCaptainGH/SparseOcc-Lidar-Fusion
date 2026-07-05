"""
SparseOcc-Lidar Main Model.

Modified from SparseOcc to support LiDAR input alongside camera input.
Adds a dedicated LiDAR preprocessing pipeline while maintaining backward
compatibility with the camera-only pipeline.

Key changes from SparseOcc:
  - Accepts LiDAR point clouds as additional input.
  - Runs LiDAR encoder to generate voxel features.
  - Passes LiDAR features to the modified transformer for fusion.
"""

import torch
import queue
import numpy as np
from mmcv.runner import get_dist_info
from mmcv.runner.fp16_utils import cast_tensor_type
from mmcv.runner import force_fp32, auto_fp16
from mmdet.registry import MODELS
from mmdet3d.models.detectors.mvx_two_stage import MVXTwoStageDetector

import sys
sys.path.append('/home/cyb/projects/Learning/SparseOCC/SparseOcc-main')
from models.utils import pad_multiple, GpuPhotoMetricDistortion


@MODELS.register_module()
class SparseOccLidar(MVXTwoStageDetector):
    """
    SparseOcc with LiDAR Fusion.

    Extends the camera-only SparseOcc detector to incorporate LiDAR
    point cloud data for improved 3D occupancy prediction.

    Args:
        pts_voxel_layer: Point cloud voxelization config (unused, for API compat).
        pts_voxel_encoder: Point cloud encoder config (unused).
        pts_middle_encoder: Middle encoder config (unused).
        pts_fusion_layer: Fusion layer config (unused).
        img_backbone: Image backbone config (ResNet-50).
        pts_backbone: Point cloud backbone config (unused).
        img_neck: Image neck config (FPN).
        pts_neck: Point cloud neck config (unused).
        pts_bbox_head: Occupancy prediction head config.
        img_roi_head: Unused.
        img_rpn_head: Unused.
        train_cfg: Training config.
        test_cfg: Testing config.
        pretrained: Pretrained weights path.
        data_aug: Data augmentation config.
        use_mask_camera: Whether to use camera mask.
    """

    def __init__(self,
                 pts_voxel_layer=None,
                 pts_voxel_encoder=None,
                 pts_middle_encoder=None,
                 pts_fusion_layer=None,
                 img_backbone=None,
                 pts_backbone=None,
                 img_neck=None,
                 pts_neck=None,
                 pts_bbox_head=None,
                 img_roi_head=None,
                 img_rpn_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 data_aug=None,
                 use_mask_camera=False,
                 **kwargs):

        super(SparseOccLidar, self).__init__(
            pts_voxel_layer, pts_voxel_encoder,
            pts_middle_encoder, pts_fusion_layer,
            img_backbone, pts_backbone, img_neck, pts_neck,
            pts_bbox_head, img_roi_head, img_rpn_head,
            train_cfg, test_cfg, pretrained
        )

        # Manually build sub-modules if super didn't (mmdet3d 1.4.0 compat)
        if not hasattr(self, 'img_backbone') and img_backbone is not None:
            from mmdet.registry import MODELS
            self.img_backbone = MODELS.build(img_backbone)
        if not hasattr(self, 'img_neck') and img_neck is not None:
            from mmdet.registry import MODELS
            self.img_neck = MODELS.build(img_neck)
        if not hasattr(self, 'pts_bbox_head') and pts_bbox_head is not None:
            from mmdet.registry import MODELS
            self.pts_bbox_head = MODELS.build(pts_bbox_head)

        self.fp16_enabled = False
        self.use_mask_camera = use_mask_camera
        self.fp16_enabled = False
        self.data_aug = data_aug
        self.color_aug = GpuPhotoMetricDistortion()

        self.memory = {}
        self.queue = queue.Queue()

    @auto_fp16(apply_to=('img'), out_fp32=True)
    def extract_img_feat(self, img):
        """Extract image features from backbone + neck."""
        img_feats = self.img_backbone(img)
        if isinstance(img_feats, dict):
            img_feats = list(img_feats.values())
        if self.with_img_neck:
            img_feats = self.img_neck(img_feats)
        return img_feats

    @auto_fp16(apply_to=('img'))
    def extract_feat(self, img, img_metas=None):
        """Extract features from images (camera only, LiDAR is handled separately)."""
        if len(img.shape) == 6:
            img = img.flatten(1, 2)

        B, N, C, H, W = img.size()
        img = img.view(B * N, C, H, W)
        img = img.float()

        if self.data_aug is not None:
            if ('img_color_aug' in self.data_aug
                    and self.data_aug['img_color_aug']
                    and self.training):
                img = self.color_aug(img)

            if 'img_norm_cfg' in self.data_aug:
                img_norm_cfg = self.data_aug['img_norm_cfg']
                norm_mean = torch.tensor(img_norm_cfg['mean'], device=img.device)
                norm_std = torch.tensor(img_norm_cfg['std'], device=img.device)

                if img_norm_cfg['to_rgb']:
                    img = img[:, [2, 1, 0], :, :]

                img = img - norm_mean.reshape(1, 3, 1, 1)
                img = img / norm_std.reshape(1, 3, 1, 1)

            for b in range(B):
                img_shape = (img.shape[2], img.shape[3], img.shape[1])
                img_metas[b]['img_shape'] = [img_shape for _ in range(N)]
                img_metas[b]['ori_shape'] = [img_shape for _ in range(N)]

            if 'img_pad_cfg' in self.data_aug:
                img_pad_cfg = self.data_aug['img_pad_cfg']
                img = pad_multiple(img, img_metas, size_divisor=img_pad_cfg['size_divisor'])
                H, W = img.shape[-2:]

        input_shape = img.shape[-2:]
        for img_meta in img_metas:
            img_meta.update(input_shape=input_shape)

        img_feats = self.extract_img_feat(img)

        img_feats_reshaped = []
        for img_feat in img_feats:
            BN, C, H, W = img_feat.size()
            img_feats_reshaped.append(img_feat.view(B, int(BN / B), C, H, W))

        return img_feats_reshaped

    def forward_pts_train(self, mlvl_feats, voxel_semantics, voxel_instances,
                          instance_class_ids, mask_camera, img_metas,
                          lidar_points=None):
        """
        Training forward pass for the occupancy head.

        Args:
            mlvl_feats: Multi-level camera features.
            voxel_semantics: [B, 200, 200, 16] GT semantic labels.
            voxel_instances: [B, 200, 200, 16] GT instance IDs.
            instance_class_ids: Per-instance class IDs.
            mask_camera: Camera visibility mask.
            img_metas: Image metadata.
            lidar_points: List of [N_i, 5] LiDAR point clouds.
        """
        outs = self.pts_bbox_head(mlvl_feats, img_metas, lidar_points=lidar_points)
        loss_inputs = [voxel_semantics, voxel_instances, instance_class_ids, outs]
        return self.pts_bbox_head.loss(*loss_inputs)

    def forward(self, return_loss=True, **kwargs):
        if return_loss:
            return self.forward_train(**kwargs)
        else:
            return self.forward_test(**kwargs)

    @force_fp32(apply_to=('img'))
    def forward_train(self, img_metas=None, img=None, voxel_semantics=None,
                      voxel_instances=None, instance_class_ids=None,
                      mask_camera=None, lidar_points=None, **kwargs):
        """Training forward pass."""
        img_feats = self.extract_feat(img=img, img_metas=img_metas)
        return self.forward_pts_train(
            img_feats, voxel_semantics, voxel_instances,
            instance_class_ids, mask_camera, img_metas,
            lidar_points=lidar_points,
        )

    def forward_test(self, img_metas, img=None, lidar_points=None, **kwargs):
        """Testing forward pass."""
        output = self.simple_test(img_metas, img, lidar_points=lidar_points)

        sem_pred = output['sem_pred'].cpu().numpy().astype(np.uint8)
        occ_loc = output['occ_loc'].cpu().numpy().astype(np.uint8)
        batch_size = sem_pred.shape[0]

        if 'pano_inst' in output and 'pano_sem' in output:
            pano_inst = output['pano_inst'].cpu().numpy().astype(np.int16)
            pano_sem = output['pano_sem'].cpu().numpy().astype(np.uint8)
            return [{
                'sem_pred': sem_pred[b:b + 1],
                'pano_inst': pano_inst[b:b + 1],
                'pano_sem': pano_sem[b:b + 1],
                'occ_loc': occ_loc[b:b + 1]
            } for b in range(batch_size)]
        else:
            return [{
                'sem_pred': sem_pred[b:b + 1],
                'occ_loc': occ_loc[b:b + 1]
            } for b in range(batch_size)]

    def simple_test_pts(self, x, img_metas, rescale=False, lidar_points=None):
        """Simple test for occupancy head."""
        outs = self.pts_bbox_head(x, img_metas, lidar_points=lidar_points)
        outs = self.pts_bbox_head.merge_occ_pred(outs)
        return outs

    def simple_test(self, img_metas, img=None, rescale=False, lidar_points=None):
        """Simple test (online or offline)."""
        world_size = get_dist_info()[1]
        if world_size == 1:
            return self.simple_test_online(
                img_metas, img, rescale, lidar_points=lidar_points
            )
        else:
            return self.simple_test_offline(
                img_metas, img, rescale, lidar_points=lidar_points
            )

    def simple_test_offline(self, img_metas, img=None, rescale=False,
                            lidar_points=None):
        """Offline test: extract features normally."""
        img_feats = self.extract_feat(img=img, img_metas=img_metas)
        return self.simple_test_pts(
            img_feats, img_metas, rescale=rescale, lidar_points=lidar_points
        )

    def simple_test_online(self, img_metas, img=None, rescale=False,
                           lidar_points=None):
        """Online test with frame-wise feature caching."""
        self.fp16_enabled = False
        assert len(img_metas) == 1

        B, N_total, C, H, W = img.shape
        num_frames = N_total // 6
        img = img.reshape(B, num_frames, 6, C, H, W)

        img_filenames = img_metas[0]['filename']
        img_shape = (H, W, C)
        img_metas[0]['img_shape'] = [img_shape for _ in range(len(img_filenames))]
        img_metas[0]['ori_shape'] = [img_shape for _ in range(len(img_filenames))]
        img_metas[0]['pad_shape'] = [img_shape for _ in range(len(img_filenames))]

        img_feats_list, img_metas_list = [], []

        for i in range(num_frames):
            img_indices = list(np.arange(i * 6, (i + 1) * 6))
            img_metas_curr = [{}]
            for k in img_metas[0].keys():
                if isinstance(img_metas[0][k], list):
                    img_metas_curr[0][k] = [
                        img_metas[0][k][j] for j in img_indices
                    ]

            if img_filenames[img_indices[0]] in self.memory:
                img_feats_curr = self.memory[img_filenames[img_indices[0]]]
            else:
                img_feats_curr = self.extract_feat(img[:, i], img_metas_curr)
                self.memory[img_filenames[img_indices[0]]] = img_feats_curr
                self.queue.put(img_filenames[img_indices[0]])
                while self.queue.qsize() > 16:
                    pop_key = self.queue.get()
                    self.memory.pop(pop_key)

            img_feats_list.append(img_feats_curr)
            img_metas_list.append(img_metas_curr)

        # Reorganize features
        feat_levels = len(img_feats_list[0])
        img_feats_reorganized = []
        for j in range(feat_levels):
            feat_l = torch.cat(
                [img_feats_list[i][j] for i in range(len(img_feats_list))], dim=0
            )
            feat_l = feat_l.flatten(0, 1)[None, ...]
            img_feats_reorganized.append(feat_l)

        img_metas_reorganized = img_metas_list[0]
        for i in range(1, len(img_metas_list)):
            for k, v in img_metas_list[i][0].items():
                if isinstance(v, list):
                    img_metas_reorganized[0][k].extend(v)

        img_feats = img_feats_reorganized
        img_metas = img_metas_reorganized
        img_feats = cast_tensor_type(img_feats, torch.half, torch.float32)

        return self.simple_test_pts(
            img_feats, img_metas, rescale=rescale, lidar_points=lidar_points
        )
