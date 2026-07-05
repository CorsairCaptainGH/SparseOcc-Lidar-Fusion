#!/bin/bash
# ==============================================================================
# Environment Setup Script for SparseOcc-Lidar
# Targets RTX 5090 (Blackwell, sm_120) with CUDA 13.0 / PyTorch 2.11+
#
# This script creates a conda environment with all dependencies needed
# to run both SparseOCC (camera-only) and SparseOcc-Lidar (camera+LiDAR).
#
# Key compatibility constraints:
#   - RTX 5090 requires CUDA >= 12.8, PyTorch >= 2.8
#   - SparseOCC uses mmcv 1.x / mmdet 2.x APIs
#   - We use mmcv 2.x / mmdet 3.x + compat_mm.py bridge layer
#
# Usage:
#   chmod +x setup_env.sh
#   bash setup_env.sh
# ==============================================================================

set -e

ENV_NAME="sparseocc_lidar"
PYTHON_VERSION="3.10"
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Use Tsinghua mirror for faster downloads in China
# Comment out if you're outside China or the mirror is slow
MIRROR="-i https://pypi.tuna.tsinghua.edu.cn/simple"

echo "============================================"
echo "SparseOcc-Lidar Environment Setup"
echo "Target: RTX 5090 (Blackwell sm_120)"
echo "CUDA: 13.0 | PyTorch: latest cu130"
echo "============================================"

# ---- Step 1: Create conda environment ----
echo ""
echo "[1/8] Creating conda environment: $ENV_NAME"
if conda env list | grep -q "$ENV_NAME"; then
    echo "  Environment '$ENV_NAME' already exists. Removing..."
    conda remove -n $ENV_NAME --all -y
fi
conda create -n $ENV_NAME python=$PYTHON_VERSION -y
echo "  Done."

# ---- Step 2: Install PyTorch with CUDA 13.0 ----
echo ""
echo "[2/8] Installing PyTorch with CUDA 13.0"
conda run -n $ENV_NAME pip install $MIRROR \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cu130
echo "  Done."

# ---- Step 3: Install mmengine ----
echo ""
echo "[3/8] Installing mmengine"
conda run -n $ENV_NAME pip install $MIRROR mmengine
echo "  Done."

# ---- Step 4: Install mmcv 2.x ----
echo ""
echo "[4/8] Installing mmcv"
# Try pre-built wheel first, fall back to source build
conda run -n $ENV_NAME pip install $MIRROR mmcv==2.2.0 2>/dev/null || {
    echo "  Trying mim install..."
    conda run -n $ENV_NAME pip install $MIRROR openmim
    conda run -n $ENV_NAME mim install mmcv==2.2.0
}
echo "  Done."

# ---- Step 5: Install mmdet 3.x ----
echo ""
echo "[5/8] Installing mmdet"
conda run -n $ENV_NAME pip install $MIRROR mmdet==3.3.0
echo "  Done."

# ---- Step 6: Install mmdet3d 1.4.x ----
echo ""
echo "[6/8] Installing mmdet3d"
conda run -n $ENV_NAME pip install $MIRROR mmdet3d==1.4.0
echo "  Done."

# ---- Step 7: Install additional dependencies ----
echo ""
echo "[7/8] Installing additional dependencies"
conda run -n $ENV_NAME pip install $MIRROR \
    nuscenes-devkit \
    opencv-python \
    opencv-python-headless \
    numba \
    scipy \
    shapely \
    pyquaternion \
    tqdm \
    tensorboard \
    setuptools==59.5.0 \
    pyyaml \
    Pillow

# turbojpeg (optional, speeds up image loading)
conda run -n $ENV_NAME pip install $MIRROR pyturbojpeg 2>/dev/null || \
    echo "  pyturbojpeg not available (non-critical)"

echo "  Done."

# ---- Step 8: Apply API compatibility patches ----
echo ""
echo "[8/8] Applying API compatibility patches"
conda run -n $ENV_NAME python "$PROJECT_DIR/patch_imports.py"
echo "  Done."

# ---- Summary ----
echo ""
echo "============================================"
echo "Setup complete!"
echo ""
echo "Activate environment:"
echo "  conda activate $ENV_NAME"
echo ""
echo "Verify environment:"
echo "  python $PROJECT_DIR/verify_env.py"
echo ""
echo "Start training:"
echo "  cd $PROJECT_DIR"
echo "  python train_lidar.py --config configs/r50_nuimg_704x256_8f_lidar.py"
echo "============================================"
