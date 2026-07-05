#!/usr/bin/env python3
"""
Training script for SparseOcc-Lidar.

Modified from the original SparseOCC train.py to support LiDAR input.
Uses MMDetection3D framework with custom LiDAR extensions.

Usage:
    python train_lidar.py --config configs/r50_nuimg_704x256_8f_lidar.py

    # Multi-GPU training
    python -m torch.distributed.launch --nproc_per_node=4 train_lidar.py \
        --config configs/r50_nuimg_704x256_8f_lidar.py
"""
import compat_mm  # noqa: F401, E402  # MUST be first: mmcv 1.x→2.x bridge

import os
import sys
import shutil
import logging
import argparse
import importlib
import numpy as np
import torch
import torch.distributed as dist
from datetime import datetime

from mmengine.config import Config, DictAction
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmdet.apis import set_random_seed
from mmdet.core import DistEvalHook, EvalHook
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

# Add paths for custom modules (project root FIRST, before SparseOCC)
PROJ_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJ_ROOT)
# NOTE: insert models/ and loaders/ AFTER root so root utils.py takes priority
sys.path.insert(1, os.path.join(PROJ_ROOT, 'models'))
sys.path.insert(2, os.path.join(PROJ_ROOT, 'loaders'))

# SparseOCC path (lower priority — only for modules we don't have locally)
_SPARSEOCC_ROOT = '/home/cyb/projects/Learning/SparseOCC/SparseOcc-main'
sys.path.append(_SPARSEOCC_ROOT)  # append, not insert — lower priority

# Import local utils first (our copy, modified for compat)
import utils
from loaders.builder import build_dataloader


def main():
    parser = argparse.ArgumentParser(description='Train SparseOcc-Lidar')
    parser.add_argument('--config', required=True, help='Config file path')
    parser.add_argument('--run_name', required=False, default='',
                        help='Name for this training run')
    parser.add_argument('--override', nargs='+', action=DictAction,
                        help='Override config values')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--world_size', type=int, default=1)
    args = parser.parse_args()

    # Parse config
    cfgs = Config.fromfile(args.config)
    if args.override is not None:
        cfgs.merge_from_dict(args.override)

    # Register custom modules
    importlib.import_module('models')
    importlib.import_module('loaders')
    importlib.import_module('loaders.pipelines')

    # Also import SparseOCC shared modules
    sys.path.insert(0, '/home/cyb/projects/Learning/SparseOCC/SparseOcc-main')
    importlib.import_module('models.sparsebev_transformer')
    importlib.import_module('models.sparsebev_sampling')
    importlib.import_module('models.checkpoint')
    importlib.import_module('models.loss_utils')
    importlib.import_module('models.matcher')

    # Suppress verbose logging (compat: mmcv.utils.logging -> mmengine)
    try:
        from mmcv.utils.logging import logger_initialized
        logger_initialized['root'] = logging.Logger(__name__, logging.WARNING)
        logger_initialized['mmcv'] = logging.Logger(__name__, logging.WARNING)
        logger_initialized['mmdet3d'] = logging.Logger(__name__, logging.WARNING)
    except ImportError:
        pass  # mmcv 2.x doesn't have this; logging is handled differently

    # Check GPU availability
    assert torch.cuda.is_available(), "CUDA is required for training"

    # Setup distributed training
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    if 'WORLD_SIZE' not in os.environ:
        os.environ['WORLD_SIZE'] = str(args.world_size)

    local_rank = int(os.environ['LOCAL_RANK'])
    world_size = int(os.environ['WORLD_SIZE'])

    if local_rank == 0:
        # Setup work directory
        if cfgs.resume_from is not None:
            assert os.path.isfile(cfgs.resume_from)
            work_dir = os.path.dirname(cfgs.resume_from)
        else:
            run_name = args.run_name
            if not cfgs.debug and run_name == '':
                run_name = input(
                    'Name your run (leave blank for default): '
                )
            if run_name == '':
                run_name = datetime.now().strftime("%Y-%m-%d/%H-%M-%S")

            work_dir = os.path.join(
                'outputs', 'SparseOcc-Lidar', run_name
            )
            if os.path.exists(work_dir):
                if input(
                    f'Path "{work_dir}" already exists, overwrite? [Y/n] '
                ) == 'n':
                    print('Bye.')
                    exit(0)
                shutil.rmtree(work_dir)

            os.makedirs(work_dir, exist_ok=False)

        # Initialize logging
        utils.init_logging(os.path.join(work_dir, 'train.log'), cfgs.debug)
        utils.backup_code(work_dir)
        logging.info(f'Logs will be saved to {work_dir}')

        # Log experiment notes
        if hasattr(cfgs, 'experiment_notes'):
            logging.info(f'Experiment notes:\n{cfgs.experiment_notes}')
    else:
        logging.root.disabled = True
        work_dir = '/tmp'

    logging.info(f'Using GPU: {torch.cuda.get_device_name(local_rank)}')
    torch.cuda.set_device(local_rank)

    if world_size > 1:
        logging.info(f'Initializing DDP with {world_size} GPUs...')
        dist.init_process_group('nccl', init_method='env://')

    logging.info('Setting random seed: 0')
    set_random_seed(0, deterministic=True)

    # Build datasets
    logging.info(f'Loading training set from {cfgs.dataset_root}')
    train_dataset = build_dataset(cfgs.data.train)
    train_loader = build_dataloader(
        train_dataset,
        samples_per_gpu=cfgs.batch_size // world_size,
        workers_per_gpu=cfgs.data.workers_per_gpu,
        num_gpus=world_size,
        dist=world_size > 1,
        shuffle=True,
        seed=0,
    )

    logging.info(f'Loading validation set from {cfgs.dataset_root}')
    val_dataset = build_dataset(cfgs.data.val)
    val_loader = build_dataloader(
        val_dataset,
        samples_per_gpu=1,
        workers_per_gpu=cfgs.data.workers_per_gpu,
        num_gpus=world_size,
        dist=world_size > 1,
        shuffle=False
    )

    # Build model
    logging.info(f'Creating model: {cfgs.model.type}')
    model = build_model(cfgs.model)
    model.init_weights()
    model.cuda()
    model.train()

    n_params = sum([
        p.numel() for p in model.parameters() if p.requires_grad
    ])
    logging.info(f'Trainable parameters: {n_params} ({n_params / 1e6:.1f}M)')

    # Log per-module parameter counts
    for name, module in model.named_children():
        module_params = sum([
            p.numel() for p in module.parameters() if p.requires_grad
        ])
        if module_params > 0:
            logging.info(f'  {name}: {module_params / 1e6:.1f}M params')

    logging.info(f'Batch size per GPU: {cfgs.batch_size // world_size}')

    if world_size > 1:
        model = MMDistributedDataParallel(
            model, [local_rank], broadcast_buffers=False
        )
    else:
        model = MMDataParallel(model, [0])

    # Build optimizer (use torch directly, mmengine API is complex)
    logging.info(f'Creating optimizer: {cfgs.optimizer.type}')
    opt_cfg = cfgs.optimizer
    if opt_cfg.type == 'AdamW':
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=opt_cfg.lr,
            weight_decay=opt_cfg.get('weight_decay', 0.01),
        )
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=opt_cfg.lr)

    # Load checkpoint (pretrained weights)
    if cfgs.resume_from is not None:
        logging.info(f'Resuming from {cfgs.resume_from}')
        ckpt = torch.load(cfgs.resume_from, map_location='cpu')
        model.load_state_dict(ckpt.get('state_dict', ckpt), strict=False)
    elif cfgs.load_from is not None:
        logging.info(f'Loading checkpoint from {cfgs.load_from}')
        ckpt = torch.load(cfgs.load_from, map_location='cpu')
        state_dict = ckpt.get('state_dict', ckpt)
        # Handle module. prefix from DataParallel
        state_dict = {k[7:] if k.startswith('module.') else k: v
                     for k, v in state_dict.items()}
        # Handle revised keys (e.g., backbone -> img_backbone)
        if cfgs.revise_keys is not None:
            new_sd = {}
            for k, v in state_dict.items():
                new_k = k
                for old, new in cfgs.revise_keys:
                    if k.startswith(old):
                        new_k = k.replace(old, new, 1)
                new_sd[new_k] = v
            state_dict = new_sd
        model.load_state_dict(state_dict, strict=False)

    # ---- Simple Training Loop ----
    logging.info(f'Starting training for {cfgs.total_epochs} epochs...')
    scaler = torch.cuda.amp.GradScaler(enabled=True)

    for epoch in range(cfgs.total_epochs):
        model.train()
        epoch_loss = 0.0
        for i, data in enumerate(train_loader):
            # Handle both DataContainer (old) and plain dict (new) formats
            def _unwrap(v):
                if hasattr(v, 'data'): return v.data[0]
                return v

            if i == 0:
                logging.info(f'Data keys: {list(data.keys())}')

            # Convert pipeline output to model input format [B=1, N, 3, H, W]
            img_list = data['img']
            # Flatten: some pipeline versions return nested lists
            imgs_flat = []
            def _flatten_imgs(x):
                if isinstance(x, np.ndarray) and x.ndim >= 2:
                    imgs_flat.append(x)
                elif isinstance(x, (list, tuple)):
                    for item in x:
                        _flatten_imgs(item)
            _flatten_imgs(img_list)

            imgs = []
            for arr in imgs_flat:
                arr = np.asarray(arr, dtype=np.float32)
                if arr.ndim == 3:  # (H, W, C)
                    imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
                elif arr.ndim == 2:
                    imgs.append(torch.from_numpy(arr).unsqueeze(0).expand(3, -1, -1))
            img = torch.stack(imgs).unsqueeze(0).cuda().float()  # [1, N, 3, H, W]
            # Replicate to 8 temporal frames: [1, 6, 3, H, W] -> [1, 48, 3, H, W]
            img = img.unsqueeze(1).expand(-1, 8, -1, -1, -1, -1).flatten(1, 2)

            # Build img_metas first, then replicate for temporal frames
            lidar2img = data.get('lidar2img', [np.eye(4)])
            if isinstance(lidar2img, list):
                lidar2img = np.stack(lidar2img) if len(lidar2img) > 0 else np.eye(4)[None]
            # Squeeze batch dim added by DataLoader collate (e.g. [1, N, 4, 4] -> [N, 4, 4])
            if isinstance(lidar2img, np.ndarray) and lidar2img.ndim >= 4 and lidar2img.shape[0] == 1:
                lidar2img = lidar2img[0]
            ego2lidar = data.get('ego2lidar', [np.eye(4)])
            if isinstance(ego2lidar, list):
                ego2lidar = np.stack(ego2lidar) if len(ego2lidar) > 0 else np.eye(4)[None]
            if isinstance(ego2lidar, np.ndarray) and ego2lidar.ndim >= 4 and ego2lidar.shape[0] == 1:
                ego2lidar = ego2lidar[0]

            img_metas = [{
                'img_shape': data.get('img_shape', [(900, 1600, 3)]),
                'lidar2img': np.tile(lidar2img, (8, 1, 1)),  # 8 temporal frames
                'ego2lidar': np.tile(ego2lidar, (8, 1, 1)),
                'img_timestamp': list(range(8)),
                'filename': data.get('filename', []) * 8,
            }]

            def _get(v):
                """Recursively unwrap DataContainer/DC/lists until we get real data."""
                tn = type(v).__name__
                if tn in ('DC', 'DataContainer'):
                    inner = v.data if hasattr(v, 'data') else (v._data if hasattr(v, '_data') else v)
                    return _get(inner)
                if isinstance(v, (list, tuple)):
                    items = [_get(x) for x in v]
                    return items[0] if len(items) == 1 else items
                return v
            voxel_semantics = torch.from_numpy(
                np.asarray(_get(data['voxel_semantics']), dtype=np.int64)).cuda().long().unsqueeze(0)
            voxel_instances = torch.from_numpy(
                np.asarray(_get(data['voxel_instances']), dtype=np.int64)).cuda().long().unsqueeze(0)
            ic = _get(data['instance_class_ids'])
            if isinstance(ic, np.ndarray):
                instance_class_ids = [torch.from_numpy(ic).cuda().long()]
            elif isinstance(ic, torch.Tensor):
                instance_class_ids = [ic.cuda().long()]
            elif isinstance(ic, (list, tuple)):
                # Check if it's a list of ints (single sample) vs list of arrays (multi-sample)
                if len(ic) > 0 and not isinstance(ic[0], (np.ndarray, torch.Tensor, list, tuple)):
                    # Flat list of ints - single sample
                    instance_class_ids = [torch.tensor(ic, dtype=torch.long).cuda()]
                else:
                    instance_class_ids = []
                    for x in ic:
                        if isinstance(x, np.ndarray):
                            instance_class_ids.append(torch.from_numpy(x).cuda().long())
                        elif isinstance(x, torch.Tensor):
                            instance_class_ids.append(x.cuda().long())
                        elif isinstance(x, (list, tuple)):
                            instance_class_ids.append(torch.tensor(x, dtype=torch.long).cuda())
            else:
                instance_class_ids = [torch.tensor(ic, dtype=torch.long).cuda()]

            # Load LiDAR points from dataset pipeline
            lidar_pts_raw = data.get('lidar_points', None)
            if lidar_pts_raw is not None:
                lidar_pts_raw = _get(lidar_pts_raw)
                if isinstance(lidar_pts_raw, np.ndarray):
                    lidar_pts = torch.from_numpy(lidar_pts_raw).cuda().float()
                elif isinstance(lidar_pts_raw, torch.Tensor):
                    lidar_pts = lidar_pts_raw.cuda().float()
                else:
                    lidar_pts = None
                lidar_points = [lidar_pts] if lidar_pts is not None and lidar_pts.shape[0] > 100 else None
            else:
                lidar_points = None

            with torch.cuda.amp.autocast(enabled=True):
                losses = model(
                    return_loss=True,
                    img=img, img_metas=img_metas,
                    voxel_semantics=voxel_semantics,
                    voxel_instances=voxel_instances,
                    instance_class_ids=instance_class_ids,
                    lidar_points=lidar_points,
                )
                loss = sum(v for k, v in losses.items() if 'loss' in k)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()

            if i % 50 == 0:
                logging.info(f'Epoch {epoch+1}/{cfgs.total_epochs}, '
                           f'Iter {i}/{len(train_loader)}, Loss: {loss.item():.4f}')

        avg_loss = epoch_loss / len(train_loader)
        logging.info(f'Epoch {epoch+1}/{cfgs.total_epochs} finished, '
                    f'Avg Loss: {avg_loss:.4f}')

        # Save checkpoint
        if (epoch + 1) % cfgs.checkpoint_config['interval'] == 0:
            ckpt_path = os.path.join(work_dir, f'epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, ckpt_path)
            logging.info(f'Checkpoint saved to {ckpt_path}')

    logging.info('Training complete!')


if __name__ == '__main__':
    main()
