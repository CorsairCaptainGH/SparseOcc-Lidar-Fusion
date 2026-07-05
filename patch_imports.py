#!/usr/bin/env python3
"""
Patch SparseOcc-Lidar shared files for mmcv 2.x / mmdet 3.x API compatibility.

Run this script AFTER installing all dependencies (setup_env.sh).
It modifies the copied SparseOCC files to use backwards-compatible imports.

Usage:
    python patch_imports.py
"""

import os
import re
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
LOADERS_DIR = os.path.join(PROJECT_ROOT, 'loaders')

# Files to add compat import at the top
FILES_TO_PATCH = [
    # Model files
    'models/sparseocc.py',
    'models/sparseocc_head.py',
    'models/sparseocc_transformer.py',
    'models/sparse_voxel_decoder.py',
    'models/sparsebev_transformer.py',
    'models/sparsebev_sampling.py',
    'models/sparsebev_head.py',
    'models/utils.py',
    'models/checkpoint.py',
    'models/loss_utils.py',
    'models/matcher.py',
    'models/backbones/vovnet.py',
    'models/bbox/utils.py',
    'models/bbox/assigners/hungarian_assigner_3d.py',
    'models/bbox/coders/nms_free_coder.py',
    'models/bbox/match_costs/match_cost.py',
    # Loader files
    'loaders/nuscenes_dataset.py',
    'loaders/nuscenes_occ_dataset.py',
    'loaders/builder.py',
    'loaders/pipelines/loading.py',
    'loaders/pipelines/transforms.py',
    # Entry scripts
    'train.py',
    'val.py',
    'timing.py',
    'viz_prediction.py',
    'train_lidar.py',
    'val_lidar.py',
]

COMPAT_IMPORT = "import compat_mm  # noqa: F401, E402  # API compatibility bridge\n"

# Specific API replacements to fix
IMPORT_REPLACEMENTS = {
    # mmcv runner imports that work with compat layer
    "from mmcv.runner import BaseModule": "# (compat) BaseModule from mmcv.runner",
    "from mmcv.runner import BaseModule, FFN": "# (compat) using mmcv.runner compat",

    # These are already handled by compat_mm monkey-patching,
    # so we just need to ensure compat_mm is imported first
}


def patch_file(filepath):
    """Add compat_mm import at the top of a Python file."""
    full_path = os.path.join(PROJECT_ROOT, filepath)
    if not os.path.exists(full_path):
        print(f"  SKIP (not found): {filepath}")
        return False

    with open(full_path, 'r') as f:
        content = f.read()

    # Check if already patched
    if 'import compat_mm' in content:
        print(f"  SKIP (already patched): {filepath}")
        return False

    # Add compat import after the first line (shebang or docstring)
    lines = content.split('\n')

    # Find insertion point (after docstring and initial comments)
    insert_idx = 0
    in_docstring = False
    docstring_char = None

    for i, line in enumerate(lines):
        stripped = line.strip()

        # Skip shebang
        if i == 0 and stripped.startswith('#!'):
            insert_idx = i + 1
            continue

        # Handle docstrings
        if not in_docstring:
            if stripped.startswith('"""') or stripped.startswith("'''"):
                if stripped.count('"""') >= 2 or stripped.count("'''") >= 2:
                    # Single-line docstring
                    insert_idx = i + 1
                    continue
                elif stripped.endswith('"""') or stripped.endswith("'''"):
                    # Might be single-line
                    insert_idx = i + 1
                    continue
                else:
                    # Multi-line docstring start
                    in_docstring = True
                    docstring_char = stripped[:3]
                    continue

        if in_docstring:
            if docstring_char in stripped:
                in_docstring = False
                insert_idx = i + 1
            continue

        # Found the right place
        insert_idx = i
        break

    # Insert compat import
    if insert_idx < len(lines):
        lines.insert(insert_idx, COMPAT_IMPORT.rstrip())
    else:
        lines.append(COMPAT_IMPORT.rstrip())

    new_content = '\n'.join(lines)

    with open(full_path, 'w') as f:
        f.write(new_content)

    print(f"  PATCHED: {filepath}")
    return True


def patch_specific_issues(filepath):
    """Fix specific mmcv 2.x / mmdet 3.x API issues."""
    full_path = os.path.join(PROJECT_ROOT, filepath)
    if not os.path.exists(full_path):
        return False

    with open(full_path, 'r') as f:
        content = f.read()

    modified = False

    # Fix: mmcv.runner.auto_fp16 not available in mmcv 2.x
    # Our compat module provides it, so this should work
    # But let's handle the case where fp16 is not needed

    # Fix: cast_tensor_type usage
    if 'cast_tensor_type' in content:
        # Already handled by compat module's mmcv.runner.fp16_utils
        pass

    # Fix: DictAction import
    if 'from mmcv import DictAction' in content:
        new_import = 'from mmengine.config import DictAction  # compat: mmcv->mmengine'
        content = content.replace(
            'from mmcv import DictAction',
            new_import
        )
        modified = True

    if modified:
        with open(full_path, 'w') as f:
            f.write(content)
        print(f"  FIXED: {filepath}")

    return modified


def main():
    print("=" * 60)
    print("Patching SparseOcc-Lidar for mmcv 2.x / mmdet 3.x compat")
    print("=" * 60)

    patched_count = 0
    for filepath in FILES_TO_PATCH:
        if patch_file(filepath):
            patched_count += 1
        patch_specific_issues(filepath)

    print(f"\nPatched {patched_count} files.")
    print("You can now run the project with:")
    print("  conda activate sparseocc_lidar")
    print("  python train_lidar.py --config configs/r50_nuimg_704x256_8f_lidar.py")


if __name__ == '__main__':
    main()
