#!/usr/bin/env python3
"""Generate sweep info pkl files in SparseOCC-compatible format."""
import os, sys, pickle, argparse
import numpy as np
from tqdm import tqdm
from nuscenes import NuScenes
from pyquaternion import Quaternion

parser = argparse.ArgumentParser()
parser.add_argument('--data-root', default='data/nuscenes')
parser.add_argument('--version', default='v1.0-trainval')
parser.add_argument('--out-dir', default='data/nuscenes')
args = parser.parse_args()

def get_cam_info(nusc, sample_data):
    pose = nusc.get('ego_pose', sample_data['ego_pose_token'])
    cs = nusc.get('calibrated_sensor', sample_data['calibrated_sensor_token'])
    sensor2ego_rot = Quaternion(cs['rotation']).rotation_matrix
    ego2global_rot = Quaternion(pose['rotation']).rotation_matrix
    sensor2global_rot = sensor2ego_rot.T @ ego2global_rot.T
    sensor2global_trans = (cs['translation'] @ ego2global_rot.T
                           + pose['translation'])
    return {
        'data_path': os.path.join(args.data_root, sample_data['filename']),
        'sensor2global_rotation': sensor2global_rot,
        'sensor2global_translation': sensor2global_trans,
        'cam_intrinsic': np.array(cs['camera_intrinsic']),
        'timestamp': sample_data['timestamp'],
    }

nusc = NuScenes(version=args.version, dataroot=args.data_root, verbose=True)

cam_types = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_RIGHT',
             'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_FRONT_LEFT']

infos = []
for sample in tqdm(nusc.sample, desc='Processing samples'):
    scene = nusc.get('scene', sample['scene_token'])
    sample_data = nusc.get('sample_data', sample['data']['CAM_FRONT'])
    ego_pose = nusc.get('ego_pose', sample_data['ego_pose_token'])
    cs = nusc.get('calibrated_sensor', sample_data['calibrated_sensor_token'])
    lidar_cs = nusc.get('calibrated_sensor',
                        nusc.get('sample_data',
                                 sample['data']['LIDAR_TOP'])['calibrated_sensor_token'])

    cams = {}
    for cam in cam_types:
        sd = nusc.get('sample_data', sample['data'][cam])
        cams[cam] = get_cam_info(nusc, sd)

    sweeps = []
    # Collect previous samples as sweeps
    prev_sample = sample
    for _ in range(60):
        if prev_sample.get('prev', '') == '':
            break
        prev_sample = nusc.get('sample', prev_sample['prev'])
        prev_cams = {}
        for cam in cam_types:
            sd = nusc.get('sample_data', prev_sample['data'][cam])
            prev_cams[cam] = get_cam_info(nusc, sd)
        sweeps.append(prev_cams)

    info = {
        'token': sample['token'],
        'scene_name': scene['name'],
        'timestamp': sample['timestamp'],
        'ego2global_translation': np.array(ego_pose['translation']),
        'ego2global_rotation': Quaternion(ego_pose['rotation']).elements.tolist(),
        'lidar2ego_translation': np.array(lidar_cs['translation']),
        'lidar2ego_rotation': Quaternion(lidar_cs['rotation']).elements.tolist(),
        'cams': cams,
        'sweeps': sweeps,
    }
    infos.append(info)

output = {'infos': infos, 'metadata': {'version': args.version}}
out_path = os.path.join(args.out_dir, f'nuscenes_infos_{"train" if "train" in args.version else "val"}_sweep.pkl')
with open(out_path, 'wb') as f:
    pickle.dump(output, f)
print(f'Saved {len(infos)} samples to {out_path}')
