#!/bin/bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd /home/cyb/projects/Learning/SparseOcc-Lidar
exec /home/cyb/miniconda3/envs/deim/bin/python -u train_lidar.py \
    --config configs/r50_nuimg_704x256_8f_lidar.py \
    --run_name run_0704
