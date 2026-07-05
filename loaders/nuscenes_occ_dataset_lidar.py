"""
nuScenes Occupancy Dataset with LiDAR support for SparseOcc-Lidar.

Extends the original NuSceneOcc dataset to also load LiDAR point clouds.
"""

import os
import mmcv
import glob
import torch
import numpy as np
from tqdm import tqdm
from mmdet.datasets import DATASETS
from torch.utils.data import Dataset as TorchDataset
from nuscenes.eval.common.utils import Quaternion
from nuscenes.utils.geometry_utils import transform_matrix
from torch.utils.data import DataLoader

# Local imports (use copies from SparseOcc-Lidar, not original SparseOCC)
import compat_mm  # noqa: F401
from models.utils import sparse2dense
# Lazy imports for evaluation (requires DVR CUDA extension compilation)
# from loaders.ray_metrics import main_rayiou, main_raypq
# from loaders.ego_pose_dataset import EgoPoseDataset

# Import class names from local config copies
occ3d_class_names = [
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk',
    'terrain', 'manmade', 'vegetation', 'free'
]
openocc_class_names = occ3d_class_names  # Same 18 classes

from .lidar_loading import load_lidar_points, load_lidar_sweeps


@DATASETS.register_module()
class NuSceneOccLidar(TorchDataset):
    """nuScenes occupancy dataset with LiDAR - standalone (no mmdet3d dep)."""

    def __init__(self, occ_gt_root, data_root='data/nuscenes/', ann_file='',
                 pipeline=None, classes=None, modality=None, test_mode=False,
                 lidar_root=None, use_lidar_sweeps=True, num_lidar_sweeps=10,
                 **kwargs):
        # Load pkl
        if ann_file and data_root and not os.path.isabs(ann_file):
            ann_file = os.path.join(data_root, ann_file)
        raw = self._load_pkl(ann_file) if ann_file else []
        if isinstance(raw, dict):
            raw = raw.get('data_list', raw.get('infos', []))
        self.data_infos = raw
        self.data_root = data_root
        self.test_mode = test_mode

        self.occ_gt_root = occ_gt_root
        self.lidar_root = lidar_root or os.path.join(data_root, 'samples/LIDAR_TOP')
        self.use_lidar_sweeps = use_lidar_sweeps
        self.num_lidar_sweeps = num_lidar_sweeps

        # Build pipeline manually
        from mmengine.dataset import Compose
        if pipeline:
            self.pipeline = Compose(pipeline)
        else:
            self.pipeline = None

        # Map tokens
        self.token2scene = {}
        for gt_path in glob.glob(os.path.join(self.occ_gt_root, '*/*/*.npz')):
            token = gt_path.split('/')[-2]
            scene_name = gt_path.split('/')[-3]
            self.token2scene[token] = scene_name
        for i in range(len(self.data_infos)):
            self.data_infos[i]['scene_name'] = self.token2scene.get(
                self.data_infos[i]['token'], '')

    def __len__(self):
        return len(self.data_infos)

    def __getitem__(self, idx):
        """Return data sample processed through pipeline."""
        info = self.data_infos[idx]
        result = self.get_data_info_by_idx(idx)

        # Apply pipeline transforms
        if hasattr(self, 'pipeline') and self.pipeline:
            result = self.pipeline(result)
        return result

    def get_data_info_by_idx(self, idx):
        """Build raw data dict for a sample (new mmdet3d 1.4.0 format)."""
        info = self.data_infos[idx]

        cam_types = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_RIGHT',
                     'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_FRONT_LEFT']

        # Build images dict (new mmdet3d format)
        images = {}
        img_paths = []
        img_timestamps = []
        lidar2img_rts = []
        lidar2cam_rts = []

        if 'cams' in info:
            for cam in cam_types:
                if cam in info['cams']:
                    cam_info = info['cams'][cam]
                    img_path = cam_info['data_path']
                    img_paths.append(img_path)
                    img_timestamps.append(cam_info['timestamp'] / 1e6)

                    lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
                    lidar2cam_t = cam_info['sensor2lidar_translation'] @ lidar2cam_r.T
                    lidar2cam_rt = np.eye(4)
                    lidar2cam_rt[:3, :3] = lidar2cam_r.T
                    lidar2cam_rt[3, :3] = -lidar2cam_t
                    intrinsic = cam_info['cam_intrinsic']
                    viewpad = np.eye(4)
                    viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
                    lidar2img_rt = (viewpad @ lidar2cam_rt.T)
                    lidar2img_rts.append(lidar2img_rt)
                    lidar2cam_rts.append(lidar2cam_rt)

                    images[cam] = {
                        'img_path': img_path,
                        'cam2img': intrinsic,
                        'lidar2cam': lidar2cam_rt,
                    }

        ego2lidar = transform_matrix(
            info.get('lidar2ego_translation', np.zeros(3)),
            Quaternion(info.get('lidar2ego_rotation', [1, 0, 0, 0])),
            inverse=True
        )

        input_dict = dict(
            sample_idx=info['token'],
            images=images,  # NEW format
            ego2global_translation=info.get('ego2global_translation', np.zeros(3)),
            ego2global_rotation=info.get('ego2global_rotation', np.eye(3)),
            lidar2ego_translation=info.get('lidar2ego_translation', np.zeros(3)),
            lidar2ego_rotation=info.get('lidar2ego_rotation', np.eye(3)),
            lidar_path=info.get('lidar_path', ''),  # LiDAR point cloud path
        )
        # Keep old format keys for backward compat
        input_dict['ego2lidar'] = [ego2lidar for _ in range(6)]
        input_dict['occ_path'] = os.path.join(
            self.occ_gt_root, info.get('scene_name', ''), info['token'], 'labels.npz')
        input_dict['img_filename'] = img_paths
        input_dict['img_timestamp'] = img_timestamps
        input_dict['lidar2img'] = lidar2img_rts
        input_dict['lidar2cam'] = lidar2cam_rts
        input_dict['sweeps'] = {'prev': info.get('sweeps', []), 'next': []}
        return input_dict
        self.occ_gt_root = occ_gt_root
        self.lidar_root = lidar_root or os.path.join(
            kwargs.get('data_root', 'data/nuscenes/'), 'samples/LIDAR_TOP'
        )
        self.use_lidar_sweeps = use_lidar_sweeps
        self.num_lidar_sweeps = num_lidar_sweeps
        self.data_infos = self._raw_data
        self.data_list = self._raw_data

        # Map tokens to scene names and LiDAR file paths
        self.token2scene = {}
        self.token2lidarpath = {}

        for gt_path in glob.glob(os.path.join(self.occ_gt_root, '*/*/*.npz')):
            token = gt_path.split('/')[-2]
            scene_name = gt_path.split('/')[-3]
            self.token2scene[token] = scene_name

        for i in range(len(self.data_infos)):
            scene_name = self.token2scene[self.data_infos[i]['token']]
            self.data_infos[i]['scene_name'] = scene_name

            # Build LiDAR path from token
            token = self.data_infos[i]['token']
            lidar_file = os.path.join(self.lidar_root, f'{token}.bin')
            if not os.path.exists(lidar_file):
                # Try alternative path format
                lidar_file = os.path.join(
                    os.path.dirname(self.lidar_root),
                    'samples/LIDAR_TOP',
                    f'{token}.pcd.bin'
                )
            self.token2lidarpath[token] = lidar_file

    @staticmethod
    def _load_pkl(ann_file):
        """Load pkl file (supports both old and new format)."""
        import pickle
        with open(ann_file, 'rb') as f:
            return pickle.load(f)

    def load_data_list(self):
        """Override: return pre-loaded data, skip mmdet3d parsing."""
        return self._raw_data

    def parse_data_info(self, raw_data_info):
        """Override: return info as-is."""
        return raw_data_info

    def full_init(self):
        """Override: skip serialization to avoid recursion."""
        self._metainfo = {}
        if self.data_list is None:
            self.data_list = self.load_data_list()
        # Skip _serialize_data which causes RecursionError
        self.serialize_data = False

    def collect_sweeps(self, index, into_past=150, into_future=0):
        """Collect camera sweeps for temporal context."""
        all_sweeps_prev = []
        curr_index = index
        while len(all_sweeps_prev) < into_past:
            curr_sweeps = self.data_infos[curr_index]['sweeps']
            if len(curr_sweeps) == 0:
                break
            all_sweeps_prev.extend(curr_sweeps)
            all_sweeps_prev.append(self.data_infos[curr_index - 1]['cams'])
            curr_index = curr_index - 1

        all_sweeps_next = []
        curr_index = index + 1
        while len(all_sweeps_next) < into_future:
            if curr_index >= len(self.data_infos):
                break
            curr_sweeps = self.data_infos[curr_index]['sweeps']
            all_sweeps_next.extend(curr_sweeps[::-1])
            all_sweeps_next.append(self.data_infos[curr_index]['cams'])
            curr_index = curr_index + 1

        return all_sweeps_prev, all_sweeps_next

    def collect_lidar_sweeps(self, index):
        """Collect LiDAR sweeps for temporal context."""
        all_lidar_sweeps = []
        # Past sweeps
        curr_index = index
        while len(all_lidar_sweeps) < self.num_lidar_sweeps:
            if curr_index < 0:
                break
            token = self.data_infos[curr_index]['token']
            lidar_path = self.token2lidarpath.get(token)
            if lidar_path:
                info = self.data_infos[curr_index]
                sweep_data = {
                    'lidar_path': lidar_path,
                    'lidar2ego_translation': info.get(
                        'lidar2ego_translation',
                        np.array([0.0, 0.0, 0.0])
                    ),
                    'lidar2ego_rotation': info.get(
                        'lidar2ego_rotation',
                        np.array([1.0, 0.0, 0.0, 0.0])
                    ),
                    'timestamp': info.get('timestamp', 0),
                }
                all_lidar_sweeps.append(sweep_data)
            curr_index -= 1

        return all_lidar_sweeps

    def get_data_info(self, index):
        """Get data info for a single sample, including LiDAR."""
        info = self.data_infos[index]
        sweeps_prev, sweeps_next = self.collect_sweeps(index)

        ego2global_translation = info['ego2global_translation']
        ego2global_rotation = info['ego2global_rotation']
        lidar2ego_translation = info['lidar2ego_translation']
        lidar2ego_rotation = info['lidar2ego_rotation']
        ego2global_rotation_mat = Quaternion(ego2global_rotation).rotation_matrix
        lidar2ego_rotation_mat = Quaternion(lidar2ego_rotation).rotation_matrix

        input_dict = dict(
            sample_idx=info['token'],
            sweeps={'prev': sweeps_prev, 'next': sweeps_next},
            timestamp=info['timestamp'] / 1e6,
            ego2global_translation=ego2global_translation,
            ego2global_rotation=ego2global_rotation_mat,
            lidar2ego_translation=lidar2ego_translation,
            lidar2ego_rotation=lidar2ego_rotation_mat,
        )

        ego2lidar = transform_matrix(
            lidar2ego_translation,
            Quaternion(lidar2ego_rotation),
            inverse=True
        )
        input_dict['ego2lidar'] = [ego2lidar for _ in range(6)]
        input_dict['occ_path'] = os.path.join(
            self.occ_gt_root, info['scene_name'], info['token'], 'labels.npz'
        )

        # ---- Camera loading (unchanged) ----
        if self.modality['use_camera']:
            img_paths = []
            img_timestamps = []
            lidar2img_rts = []

            for _, cam_info in info['cams'].items():
                img_paths.append(os.path.relpath(cam_info['data_path']))
                img_timestamps.append(cam_info['timestamp'] / 1e6)

                lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
                lidar2cam_t = cam_info['sensor2lidar_translation'] @ lidar2cam_r.T

                lidar2cam_rt = np.eye(4)
                lidar2cam_rt[:3, :3] = lidar2cam_r.T
                lidar2cam_rt[3, :3] = -lidar2cam_t

                intrinsic = cam_info['cam_intrinsic']
                viewpad = np.eye(4)
                viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
                lidar2img_rt = (viewpad @ lidar2cam_rt.T)
                lidar2img_rts.append(lidar2img_rt)

            input_dict.update(dict(
                img_filename=img_paths,
                img_timestamp=img_timestamps,
                lidar2img=lidar2img_rts,
            ))

        # ---- LiDAR loading (NEW) ----
        if self.modality.get('use_lidar', True):
            # Keyframe LiDAR
            lidar_path = self.token2lidarpath.get(info['token'])
            if lidar_path and os.path.exists(lidar_path):
                keyframe_points = load_lidar_points(
                    lidar_path,
                    lidar2ego_translation=lidar2ego_translation,
                    lidar2ego_rotation=lidar2ego_rotation,
                    ego2global_translation=ego2global_translation,
                    ego2global_rotation=ego2global_rotation_mat,
                    num_features=5,
                )
            else:
                keyframe_points = np.zeros((1, 5), dtype=np.float32)

            input_dict['lidar_points'] = keyframe_points

            # LiDAR sweeps (if enabled)
            if self.use_lidar_sweeps:
                lidar_sweeps_info = self.collect_lidar_sweeps(index)
                input_dict['lidar_sweeps_info'] = lidar_sweeps_info

        if not self.test_mode:
            annos = self.get_ann_info(index)
            input_dict['ann_info'] = annos

        return input_dict

    def evaluate(self, occ_results, runner=None, show_dir=None, **eval_kwargs):
        """Evaluate occupancy predictions (deferred imports for compilation)."""
        from loaders.ray_metrics import main_rayiou, main_raypq
        from loaders.ego_pose_dataset import EgoPoseDataset

        occ_gts, occ_preds, inst_gts, inst_preds, lidar_origins = [], [], [], [], []
        print('\nStarting Evaluation...')

        sample_tokens = [info['token'] for info in self.data_infos]

        for batch in DataLoader(
            EgoPoseDataset(self.data_infos), num_workers=8
        ):
            token = batch[0][0]
            output_origin = batch[1]

            data_id = sample_tokens.index(token)
            info = self.data_infos[data_id]

            occ_path = os.path.join(
                self.occ_gt_root, info['scene_name'],
                info['token'], 'labels.npz'
            )
            occ_gt = np.load(occ_path, allow_pickle=True)
            gt_semantics = occ_gt['semantics']

            occ_pred = occ_results[data_id]
            sem_pred = torch.from_numpy(occ_pred['sem_pred'])
            occ_loc = torch.from_numpy(
                occ_pred['occ_loc'].astype(np.int64)
            )

            data_type = self.occ_gt_root.split('/')[-1]
            if data_type == 'occ3d' or data_type == 'occ3d_panoptic':
                occ_class_names = occ3d_class_names
            elif data_type == 'openocc_v2':
                occ_class_names = openocc_class_names
            else:
                raise ValueError
            free_id = len(occ_class_names) - 1

            occ_size = list(gt_semantics.shape)
            sem_pred, _ = sparse2dense(
                occ_loc, sem_pred, dense_shape=occ_size,
                empty_value=free_id
            )
            sem_pred = sem_pred.squeeze(0).numpy()

            if 'pano_inst' in occ_pred.keys():
                pano_inst = torch.from_numpy(occ_pred['pano_inst'])
                pano_sem = torch.from_numpy(occ_pred['pano_sem'])

                pano_inst, _ = sparse2dense(
                    occ_loc, pano_inst, dense_shape=occ_size, empty_value=0
                )
                pano_sem, _ = sparse2dense(
                    occ_loc, pano_sem, dense_shape=occ_size,
                    empty_value=free_id
                )
                pano_inst = pano_inst.squeeze(0).numpy()
                pano_sem = pano_sem.squeeze(0).numpy()
                sem_pred = pano_sem

                gt_instances = occ_gt['instances']
                inst_gts.append(gt_instances)
                inst_preds.append(pano_inst)

            lidar_origins.append(output_origin)
            occ_gts.append(gt_semantics)
            occ_preds.append(sem_pred)

        if len(inst_preds) > 0:
            results = main_raypq(
                occ_preds, occ_gts, inst_preds, inst_gts,
                lidar_origins, occ_class_names=occ_class_names
            )
            results.update(main_rayiou(
                occ_preds, occ_gts, lidar_origins,
                occ_class_names=occ_class_names
            ))
            return results
        else:
            return main_rayiou(
                occ_preds, occ_gts, lidar_origins,
                occ_class_names=occ_class_names
            )

    def format_results(self, occ_results, submission_prefix, **kwargs):
        if submission_prefix is not None:
            mmcv.mkdir_or_exist(submission_prefix)

        for index, occ_pred in enumerate(tqdm(occ_results)):
            info = self.data_infos[index]
            sample_token = info['token']
            save_path = os.path.join(
                submission_prefix, '{}.npz'.format(sample_token)
            )
            np.savez_compressed(save_path, occ_pred.astype(np.uint8))

        print('\nFinished.')
