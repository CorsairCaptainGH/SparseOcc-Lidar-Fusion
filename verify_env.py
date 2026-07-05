#!/usr/bin/env python3
"""
Environment Verification Script for SparseOcc-Lidar.

Run after setup_env.sh to verify all dependencies are correctly installed.

Usage:
    conda activate sparseocc_lidar
    python verify_env.py
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 60)
print("SparseOcc-Lidar Environment Verification")
print("=" * 60)

errors = []
warnings = []

# ---- 1. PyTorch + CUDA ----
print("\n[1/8] PyTorch & CUDA...")
try:
    import torch
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA: {torch.version.cuda}")
    print(f"  cuDNN: {torch.backends.cudnn.version()}")

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_count = torch.cuda.device_count()
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / 1024**3
        print(f"  GPU: {gpu_name} x{gpu_count} ({gpu_mem:.0f} GB)")

        # Verify RTX 5090 (Blackwell) support
        major, minor = torch.cuda.get_device_capability(0)
        print(f"  Compute Capability: {major}.{minor}")
        if major < 8:
            errors.append(f"GPU too old for RTX 5090 features (got sm_{major}{minor})")

        # Test CUDA kernel
        x = torch.randn(1000, 1000, device='cuda')
        y = x @ x.T
        del x, y
        torch.cuda.empty_cache()
        print(f"  CUDA kernel test: PASSED")
    else:
        errors.append("CUDA not available")

except Exception as e:
    errors.append(f"PyTorch/CUDA check failed: {e}")

# ---- 2. mmengine ----
print("\n[2/8] mmengine...")
try:
    import mmengine
    print(f"  mmengine: {mmengine.__version__}")
except Exception as e:
    errors.append(f"mmengine import failed: {e}")

# ---- 3. mmcv ----
print("\n[3/8] mmcv...")
try:
    import mmcv
    print(f"  mmcv: {mmcv.__version__}")

    # Check key APIs
    from mmcv.runner import BaseModule
    print(f"  mmcv.runner.BaseModule: OK")

    from mmcv.cnn.bricks.transformer import FFN
    print(f"  mmcv.cnn.bricks.transformer.FFN: OK")

    from mmcv.cnn.bricks import ConvTranspose3d, Conv3d
    print(f"  mmcv.cnn.bricks.Conv3d: OK")

except Exception as e:
    errors.append(f"mmcv check failed: {e}")

# ---- 4. mmdet ----
print("\n[4/8] mmdet...")
try:
    import mmdet
    print(f"  mmdet: {mmdet.__version__}")

    from mmdet.registry import MODELS, DATASETS, TRANSFORMS
    print(f"  mmdet.registry: OK")

except Exception as e:
    errors.append(f"mmdet check failed: {e}")

# ---- 5. mmdet3d ----
print("\n[5/8] mmdet3d...")
try:
    import mmdet3d
    print(f"  mmdet3d: {mmdet3d.__version__}")

    from mmdet3d.datasets import NuScenesDataset
    print(f"  NuScenesDataset: OK")

    from mmdet3d.models.detectors.mvx_two_stage import MVXTwoStageDetector
    print(f"  MVXTwoStageDetector: OK")

    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    print(f"  build_dataset/build_model: OK")

except Exception as e:
    errors.append(f"mmdet3d check failed: {e}")

# ---- 6. Compatibility Layer ----
print("\n[6/8] compat_mm...")
try:
    import compat_mm
    compat_mm.print_compat_info()
    print(f"  compat_mm bridge: ACTIVE")
except Exception as e:
    errors.append(f"compat_mm failed: {e}")

# ---- 7. Additional Dependencies ----
print("\n[7/8] Additional packages...")
deps = {
    'numpy': 'numpy',
    'cv2': 'opencv-python',
    'numba': 'numba',
    'scipy': 'scipy',
    'nuscenes': 'nuscenes-devkit',
    'pyquaternion': 'pyquaternion',
    'tqdm': 'tqdm',
    'yaml': 'pyyaml',
}
for mod, pkg in deps.items():
    try:
        __import__(mod)
        print(f"  {pkg}: OK")
    except ImportError:
        warnings.append(f"{pkg} not installed (non-critical)")

# ---- 8. SparseOcc-Lidar Modules ----
print("\n[8/8] SparseOcc-Lidar modules...")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models'))

new_modules = [
    'rotary_3d_pos_enc',
    'lidar_encoder',
    'voxel_fusion',
    'query_init',
]
for mod in new_modules:
    try:
        m = __import__(mod)
        print(f"  models.{mod}: OK")
    except Exception as e:
        errors.append(f"models.{mod}: {e}")

# ---- Summary ----
print("\n" + "=" * 60)
if errors:
    print(f"ERRORS ({len(errors)}):")
    for e in errors:
        print(f"  ✗ {e}")
    print("\nPlease fix the errors above before training.")

if warnings:
    print(f"WARNINGS ({len(warnings)}):")
    for w in warnings:
        print(f"  ⚠ {w}")

if not errors:
    print("✓ All checks passed! Environment is ready for training.")
    print("\nTo start training:")
    print("  python train_lidar.py --config configs/r50_nuimg_704x256_8f_lidar.py")

print("=" * 60)
sys.exit(1 if errors else 0)
