#!/usr/bin/env python3
"""
Validation script for SparseOcc-Lidar.

Evaluates trained SparseOcc-Lidar models on the nuScenes validation set.

Usage:
    python val_lidar.py --config configs/r50_nuimg_704x256_8f_lidar.py \
        --checkpoint outputs/SparseOcc-Lidar/run_name/epoch_24.pth
"""
import compat_mm  # noqa: F401, E402  # MUST be first: mmcv 1.x→2.x bridge

import os
import sys
import logging
import argparse
import importlib
import torch
from mmengine.config import Config, DictAction
from mmcv.parallel import MMDataParallel
from mmdet.apis import set_random_seed
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

# Add paths
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'loaders'))
sys.path.insert(0, '/home/cyb/projects/Learning/SparseOCC/SparseOcc-main')

from loaders.builder import build_dataloader


def main():
    parser = argparse.ArgumentParser(description='Validate SparseOcc-Lidar')
    parser.add_argument('--config', required=True, help='Config file path')
    parser.add_argument('--checkpoint', required=True,
                        help='Model checkpoint path')
    parser.add_argument('--override', nargs='+', action=DictAction,
                        help='Override config values')
    parser.add_argument('--gpu_id', type=int, default=0,
                        help='GPU ID to use')
    parser.add_argument('--out_dir', type=str, default=None,
                        help='Output directory for results')
    args = parser.parse_args()

    # Parse config
    cfgs = Config.fromfile(args.config)
    if args.override is not None:
        cfgs.merge_from_dict(args.override)

    # Register custom modules
    importlib.import_module('models')
    importlib.import_module('loaders')
    importlib.import_module('loaders.pipelines')
    importlib.import_module('models.sparsebev_transformer')
    importlib.import_module('models.sparsebev_sampling')

    # Suppress verbose logging
    from mmcv.utils.logging import logger_initialized
    logger_initialized['root'] = logging.Logger(__name__, logging.WARNING)
    logger_initialized['mmcv'] = logging.Logger(__name__, logging.WARNING)
    logger_initialized['mmdet3d'] = logging.Logger(__name__, logging.WARNING)

    # Setup
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device(f'cuda:{args.gpu_id}')
    torch.cuda.set_device(args.gpu_id)

    logging.info(f'Using GPU: {torch.cuda.get_device_name(args.gpu_id)}')
    set_random_seed(0, deterministic=True)

    # Build dataset
    logging.info(f'Loading validation set from {cfgs.dataset_root}')
    val_dataset = build_dataset(cfgs.data.val)
    val_loader = build_dataloader(
        val_dataset,
        samples_per_gpu=1,
        workers_per_gpu=cfgs.data.workers_per_gpu,
        num_gpus=1,
        dist=False,
        shuffle=False
    )

    # Build model
    logging.info(f'Creating model: {cfgs.model.type}')
    model = build_model(cfgs.model)
    model.init_weights()
    model = model.cuda()
    model.eval()

    # Load checkpoint
    logging.info(f'Loading checkpoint from {args.checkpoint}')
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    # Handle DataParallel/DDP wrapping
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            k = k[7:]
        new_state_dict[k] = v

    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
    if missing:
        logging.warning(f'Missing keys: {missing}')
    if unexpected:
        logging.warning(f'Unexpected keys: {unexpected}')

    model = MMDataParallel(model, [args.gpu_id])

    # Run evaluation
    logging.info('Starting evaluation...')
    results = []
    with torch.no_grad():
        for i, data in enumerate(val_loader):
            if i % 100 == 0:
                logging.info(f'Processing batch {i}/{len(val_loader)}')

            img = data['img'].data[0].cuda()
            img_metas = data['img_metas'].data[0]

            # Handle LiDAR points
            lidar_points = None
            if 'lidar_points' in data:
                lp = data['lidar_points'].data[0]
                if isinstance(lp, list):
                    lidar_points = [p.cuda() if torch.is_tensor(p) else p
                                    for p in lp]
                elif torch.is_tensor(lp):
                    lidar_points = [lp.cuda()]

            output = model(
                return_loss=False,
                img=img,
                img_metas=img_metas,
                lidar_points=lidar_points,
            )
            results.extend(output)

    # Compute metrics
    logging.info('Computing metrics...')
    eval_results = val_dataset.evaluate(results)

    # Print results
    logging.info('\n' + '=' * 60)
    logging.info('Evaluation Results:')
    logging.info('=' * 60)
    for k, v in eval_results.items():
        if isinstance(v, float):
            logging.info(f'  {k}: {v:.4f}')
        else:
            logging.info(f'  {k}: {v}')

    # Save results
    if args.out_dir is not None:
        os.makedirs(args.out_dir, exist_ok=True)
        import json
        result_path = os.path.join(args.out_dir, 'eval_results.json')
        with open(result_path, 'w') as f:
            json.dump(eval_results, f, indent=2)
        logging.info(f'Results saved to {result_path}')

    logging.info('Evaluation complete!')


if __name__ == '__main__':
    main()
