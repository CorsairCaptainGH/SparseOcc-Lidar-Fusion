"""
API Compatibility Layer for SparseOcc-Lidar.

Bridges the gap between SparseOCC's mmcv 1.x / mmdet 2.x API usage
and the mmcv 2.x / mmdet 3.x / mmengine APIs required for RTX 5090.

Import this module BEFORE importing any SparseOCC/SparseOcc-Lidar modules
to enable backward-compatible API paths.

Usage:
    import compat_mm  # noqa: F401  # must be first
    from models.sparseocc_lidar import SparseOccLidar

Or add this to your training script:
    import compat_mm  # at the very top, before other imports
"""

import sys
import types
import warnings
import functools
import numpy as np
import torch
import torch.nn as nn

# ============================================================================
# mmcv API Compatibility (mmcv 1.x → mmcv 2.x + mmengine)
# ============================================================================

# Mock mmcv._ext (CUDA ops module) BEFORE importing mmcv
# SparseOcc has its own CUDA ops in csrc/, so we don't need mmcv's CUDA ops
# This must be done before `import mmcv` to prevent ImportError when
# mmcv/ops/__init__.py tries to import the compiled CUDA extension
class _MockExtModule(types.ModuleType):
    """Auto-generating mock for mmcv CUDA extension modules."""
    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        def _dummy(*args, **kwargs):
            raise RuntimeError(
                f"mmcv CUDA op '{name}' was called but mmcv._ext is mocked. "
                f"This op is not needed for SparseOcc occupancy prediction. "
                f"Install mmcv with CUDA ops for full functionality."
            )
        return _dummy

# Pre-register mock _ext before mmcv tries to import it
import importlib as _importlib
try:
    _importlib.import_module('mmcv._ext')
except ImportError:
    sys.modules['mmcv._ext'] = _MockExtModule('mmcv._ext')

import mmcv

# Provide old-mmcv-style imports via mmengine
import mmengine
import mmengine.model
import mmengine.dist
import mmengine.runner
import mmengine.hooks
import mmengine.optim
import mmengine.logging
import mmengine.config

# --- mmcv.runner compat ---
# mmcv 2.x removed mmcv.runner; monkey-patch it from mmengine
if not hasattr(mmcv, 'runner'):
    mmcv.runner = types.ModuleType('mmcv.runner')
    sys.modules['mmcv.runner'] = mmcv.runner

# mmcv.runner.BaseModule -> mmengine.model.BaseModule
if not hasattr(mmcv.runner, 'BaseModule'):
    mmcv.runner.BaseModule = mmengine.model.BaseModule

# mmcv.runner.EpochBasedRunner -> mmengine.runner.Runner
if not hasattr(mmcv.runner, 'EpochBasedRunner'):
    mmcv.runner.EpochBasedRunner = mmengine.runner.Runner

# mmcv.runner.get_dist_info -> mmengine.dist.get_dist_info
if not hasattr(mmcv.runner, 'get_dist_info'):
    mmcv.runner.get_dist_info = mmengine.dist.get_dist_info

# mmcv.runner.build_optimizer -> mmengine.optim.build_optimizer
if not hasattr(mmcv.runner, 'build_optimizer'):
    try:
        from mmengine.optim import build_optimizer as _build_optimizer
        mmcv.runner.build_optimizer = _build_optimizer
    except ImportError:
        pass

# mmcv.runner.force_fp32 decorator
if not hasattr(mmcv.runner, 'force_fp32'):
    def force_fp32(apply_to=None, out_fp32=False):
        """Decorator to cast inputs to fp32 (no-op in new mmcv)."""
        def decorator(func):
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                return func(*args, **kwargs)
            return wrapper
        return decorator
    mmcv.runner.force_fp32 = force_fp32

# mmcv.runner.auto_fp16 decorator
if not hasattr(mmcv.runner, 'auto_fp16'):
    def auto_fp16(apply_to=None, out_fp32=False):
        """Decorator for mixed precision (no-op, use torch.amp instead)."""
        def decorator(func):
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                return func(*args, **kwargs)
            return wrapper
        return decorator
    mmcv.runner.auto_fp16 = auto_fp16

# mmcv.runner.fp16_utils.cast_tensor_type
if not hasattr(mmcv.runner, 'fp16_utils'):
    _fp16_mod = types.ModuleType('mmcv.runner.fp16_utils')
    def _cast_tensor_type(inputs, src_type, dst_type):
        """Cast tensor types (handle torch.amp type conversion)."""
        if isinstance(inputs, torch.Tensor):
            return inputs.to(dst_type)
        elif isinstance(inputs, (list, tuple)):
            return type(inputs)(
                _cast_tensor_type(x, src_type, dst_type)
                for x in inputs
            )
        elif isinstance(inputs, dict):
            return {
                k: _cast_tensor_type(v, src_type, dst_type)
                for k, v in inputs.items()
            }
        return inputs
    _fp16_mod.cast_tensor_type = _cast_tensor_type
    sys.modules['mmcv.runner.fp16_utils'] = _fp16_mod
    mmcv.runner.fp16_utils = _fp16_mod

# mmcv.runner.load_checkpoint
if not hasattr(mmcv.runner, 'load_checkpoint'):
    try:
        from mmengine.runner.checkpoint import load_checkpoint as _lc
        mmcv.runner.load_checkpoint = _lc
    except ImportError:
        pass

# --- mmcv.parallel compat ---
if not hasattr(mmcv, 'parallel'):
    mmcv.parallel = types.ModuleType('mmcv.parallel')
    sys.modules['mmcv.parallel'] = mmcv.parallel

# DataContainer (removed in mmcv 2.x, needed by SparseOCC)
if not hasattr(mmcv.parallel, 'DataContainer'):
    class DataContainer:
        """Mock DataContainer for backward compat with mmcv 1.x code.

        In mmcv 1.x, this wrapped tensors with metadata for collate.
        In mmcv 2.x, we just pass through the raw data.
        """
        def __init__(self, data, stack=False, padding_value=0, cpu_only=False,
                     pad_dims=2):
            self.data = data
            self._data = data
            self.stack = stack
            self.padding_value = padding_value
            self.cpu_only = cpu_only
            self.pad_dims = pad_dims

        def __repr__(self):
            return f'DataContainer({self.data})'

        @property
        def shape(self):
            if hasattr(self.data, 'shape'):
                return self.data.shape
            return None

    mmcv.parallel.DataContainer = DataContainer
    # Also export as DC (common alias)
    mmcv.parallel.DC = DataContainer

if not hasattr(mmcv.parallel, 'MMDataParallel'):
    mmcv.parallel.MMDataParallel = nn.DataParallel

if not hasattr(mmcv.parallel, 'MMDistributedDataParallel'):
    try:
        from mmengine.model import MMDistributedDataParallel
        mmcv.parallel.MMDistributedDataParallel = MMDistributedDataParallel
    except ImportError:
        from torch.nn.parallel import DistributedDataParallel
        mmcv.parallel.MMDistributedDataParallel = DistributedDataParallel

# --- mmcv.cnn compat ---
# mmcv.cnn.bricks, mmcv.cnn.bricks.transformer, etc.
# These should still exist in mmcv 2.x
try:
    import mmcv.cnn
except ImportError:
    pass

# mmcv.cnn.bias_init_with_prob
if not hasattr(mmcv.cnn, 'bias_init_with_prob'):
    def bias_init_with_prob(prob):
        """Initialize bias with logit of probability."""
        import math
        return math.log(prob / (1 - prob + 1e-8))
    mmcv.cnn.bias_init_with_prob = bias_init_with_prob

# --- mmcv.Config and mmcv.ConfigDict ---
try:
    from mmengine.config import Config
    if not hasattr(mmcv, 'Config'):
        mmcv.Config = Config
except ImportError:
    pass

try:
    from mmengine.config import ConfigDict
    if not hasattr(mmcv, 'ConfigDict'):
        mmcv.ConfigDict = ConfigDict
except ImportError:
    pass


# ============================================================================
# mmdet API Compatibility (mmdet 2.x → mmdet 3.x)
# ============================================================================

import mmdet

# Ensure mmdet has the old submodule structure
# IMPORTANT: Do NOT register in sys.modules (would shadow real subpackages like
# mmdet.models.task_modules used by mmdet3d). Only attach as attributes.
if not hasattr(mmdet, 'models'):
    mmdet.models = types.ModuleType('mmdet.models')

if not hasattr(mmdet, 'core'):
    mmdet.core = types.ModuleType('mmdet.core')
    sys.modules['mmdet.core'] = mmdet.core  # OK: no real mmdet.core in mmdet 3.x

if not hasattr(mmdet, 'datasets'):
    mmdet.datasets = types.ModuleType('mmdet.datasets')

if not hasattr(mmdet, 'apis'):
    mmdet.apis = types.ModuleType('mmdet.apis')

# --- mmdet.models.DETECTORS / HEADS -> MODELS registry ---
try:
    from mmdet.registry import MODELS
    mmdet.models.DETECTORS = MODELS
    mmdet.models.HEADS = MODELS
except ImportError:
    pass

# --- mmdet.models.builder ---
if not hasattr(mmdet.models, 'builder'):
    mmdet.models.builder = types.ModuleType('mmdet.models.builder')
    try:
        from mmdet.registry import MODELS
        mmdet.models.builder.build_loss = MODELS.build
    except ImportError:
        pass

# --- mmdet.models.utils ---
if not hasattr(mmdet.models, 'utils'):
    mmdet.models.utils = types.ModuleType('mmdet.models.utils')
    try:
        from mmdet.registry import TRANSFORMER
        mmdet.models.utils.build_transformer = TRANSFORMER.build
    except ImportError:
        pass

    # mmdet.models.utils.builder
    if not hasattr(mmdet.models.utils, 'builder'):
        mmdet.models.utils.builder = types.ModuleType('mmdet.models.utils.builder')
        try:
            from mmdet.registry import TRANSFORMER
            mmdet.models.utils.builder.TRANSFORMER = TRANSFORMER
        except ImportError:
            pass

# --- mmdet.models.dense_heads ---
if not hasattr(mmdet.models, 'dense_heads'):
    mmdet.models.dense_heads = types.ModuleType('mmdet.models.dense_heads')
    mmdet.models.dense_heads.DETRHead = nn.Module

# mmdet.core.DistEvalHook, EvalHook — not in mmengine, provide mocks
if not hasattr(mmdet.core, 'EvalHook'):
    from mmengine.hooks import Hook as _BaseHook
    class EvalHook(_BaseHook):
        """Mock EvalHook for backward compat. Uses mmengine's built-in eval."""
        def __init__(self, dataloader, interval=1, gpu_collect=False, **kwargs):
            super().__init__()
            self.dataloader = dataloader
            self.interval = interval
        def after_train_epoch(self, runner):
            pass  # Evaluation handled by mmengine Runner natively
    mmdet.core.EvalHook = EvalHook

if not hasattr(mmdet.core, 'DistEvalHook'):
    mmdet.core.DistEvalHook = mmdet.core.EvalHook  # Same API in mmengine

# mmdet.core.multi_apply
if not hasattr(mmdet.core, 'multi_apply'):
    def multi_apply(func, *args, **kwargs):
        """Apply function to each element of the input lists (like old mmdet)."""
        pfunc = functools.partial(func, **kwargs) if kwargs else func
        map_results = map(pfunc, *args)
        return tuple(map(list, zip(*map_results)))
    mmdet.core.multi_apply = multi_apply

# mmdet.core.reduce_mean
if not hasattr(mmdet.core, 'reduce_mean'):
    def reduce_mean(tensor):
        """Reduce mean across all processes."""
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return tensor
        tensor = tensor.clone()
        torch.distributed.all_reduce(
            tensor.div_(torch.distributed.get_world_size()),
            op=torch.distributed.ReduceOp.SUM
        )
        return tensor
    mmdet.core.reduce_mean = reduce_mean

# mmdet.core.bbox compat
if not hasattr(mmdet.core, 'bbox'):
    mmdet.core.bbox = types.ModuleType('mmdet.core.bbox')

# mmdet.core.bbox.builder.BBOX_ASSIGNERS
if not hasattr(mmdet.core.bbox, 'builder'):
    mmdet.core.bbox.builder = types.ModuleType('mmdet.core.bbox.builder')
    try:
        from mmdet.registry import TASK_UTILS
        mmdet.core.bbox.builder.BBOX_ASSIGNERS = TASK_UTILS
        mmdet.core.bbox.builder.BBOX_CODERS = TASK_UTILS
    except ImportError:
        pass

# mmdet.core.bbox.match_costs
if not hasattr(mmdet.core.bbox, 'match_costs'):
    mmdet.core.bbox.match_costs = types.ModuleType('mmdet.core.bbox.match_costs')

if not hasattr(mmdet.core.bbox.match_costs, 'build_match_cost'):
    try:
        from mmdet.registry import TASK_UTILS
        mmdet.core.bbox.match_costs.build_match_cost = TASK_UTILS.build
    except ImportError:
        pass

try:
    from mmdet.registry import TASK_UTILS
    if not hasattr(mmdet.core.bbox.match_costs, 'builder'):
        mmdet.core.bbox.match_costs.builder = types.ModuleType(
            'mmdet.core.bbox.match_costs.builder'
        )
        mmdet.core.bbox.match_costs.builder.MATCH_COST = TASK_UTILS
except ImportError:
    pass

# mmdet.core.bbox.assigners
if not hasattr(mmdet.core.bbox, 'assigners'):
    mmdet.core.bbox.assigners = types.ModuleType('mmdet.core.bbox.assigners')
    mmdet.core.bbox.assigners.BaseAssigner = object
    mmdet.core.bbox.assigners.AssignResult = type('AssignResult', (), {})

# mmdet.core.bbox.BaseBBoxCoder
if not hasattr(mmdet.core.bbox, 'BaseBBoxCoder'):
    mmdet.core.bbox.BaseBBoxCoder = object

# mmdet.datasets.DATASETS
try:
    from mmdet.registry import DATASETS
    if not hasattr(mmdet.datasets, 'DATASETS'):
        mmdet.datasets.DATASETS = DATASETS
except ImportError:
    pass

# mmdet.datasets.builder.PIPELINES
try:
    from mmdet.registry import TRANSFORMS
    if not hasattr(mmdet.datasets, 'builder'):
        mmdet.datasets.builder = types.ModuleType('mmdet.datasets.builder')
        sys.modules['mmdet.datasets.builder'] = mmdet.datasets.builder
    if not hasattr(mmdet.datasets.builder, 'PIPELINES'):
        mmdet.datasets.builder.PIPELINES = TRANSFORMS
except ImportError:
    pass

# mmdet.datasets.builder.worker_init_fn
if not hasattr(mmdet.datasets.builder, 'worker_init_fn'):
    import random
    import numpy as np
    def worker_init_fn(worker_id, num_workers, rank, seed):
        worker_seed = num_workers * rank + worker_id + seed
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
    mmdet.datasets.builder.worker_init_fn = worker_init_fn

# mmdet.datasets.samplers
if not hasattr(mmdet.datasets, 'samplers'):
    mmdet.datasets.samplers = types.ModuleType('mmdet.datasets.samplers')
    from torch.utils.data import DistributedSampler, Sampler
    class GroupSampler(Sampler):
        def __init__(self, dataset, samples_per_gpu=1, num_replicas=None, rank=None, shuffle=True, seed=0):
            self.dataset = dataset
            self.samples_per_gpu = samples_per_gpu
            self.num_replicas = num_replicas or 1
            self.rank = rank or 0
            self.shuffle = shuffle
            self.seed = seed
            self.num_samples = len(dataset)
        def __iter__(self):
            indices = list(range(len(self.dataset)))
            if self.shuffle:
                g = torch.Generator()
                g.manual_seed(self.seed)
                indices = torch.randperm(len(indices), generator=g).tolist()
            return iter(indices)
        def __len__(self):
            return self.num_samples

    mmdet.datasets.samplers.GroupSampler = GroupSampler
    mmdet.datasets.samplers.DistributedGroupSampler = DistributedSampler
    mmdet.datasets.samplers.DistributedSampler = DistributedSampler

# mmdet.datasets.pipelines.to_tensor
if not hasattr(mmdet.datasets, 'pipelines'):
    mmdet.datasets.pipelines = types.ModuleType('mmdet.datasets.pipelines')
    sys.modules['mmdet.datasets.pipelines'] = mmdet.datasets.pipelines

if not hasattr(mmdet.datasets.pipelines, 'to_tensor'):
    def to_tensor(data):
        if isinstance(data, torch.Tensor):
            return data
        elif isinstance(data, np.ndarray):
            return torch.from_numpy(data)
        elif isinstance(data, (list, tuple)):
            return type(data)(to_tensor(x) for x in data)
        return data
    mmdet.datasets.pipelines.to_tensor = to_tensor

# mmdet.models.dense_heads.DETRHead
if not hasattr(mmdet.models, 'dense_heads'):
    mmdet.models.dense_heads = types.ModuleType('mmdet.models.dense_heads')
    mmdet.models.dense_heads.DETRHead = nn.Module

# mmdet.apis.set_random_seed
try:
    import mmdet.apis as _mmdet_apis
except ImportError:
    mmdet.apis = types.ModuleType('mmdet.apis')

if not hasattr(mmdet.apis, 'set_random_seed'):
    import random
    import numpy as np
    def set_random_seed(seed, deterministic=False):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    mmdet.apis.set_random_seed = set_random_seed


# ============================================================================
# mmdet3d API Compatibility
# ============================================================================
# Most mmdet3d 1.4.x APIs should be compatible with 1.0.0rc6
# Just need to ensure core module paths exist

try:
    import mmdet3d
except ImportError:
    pass

# mmdet3d.core.bbox.coders.build_bbox_coder
if not hasattr(mmdet3d, 'core'):
    mmdet3d.core = types.ModuleType('mmdet3d.core')

if not hasattr(mmdet3d.core, 'bbox'):
    mmdet3d.core.bbox = types.ModuleType('mmdet3d.core.bbox')
    mmdet3d.core.bbox.coders = types.ModuleType('mmdet3d.core.bbox.coders')
    mmdet3d.core.bbox.structures = types.ModuleType(
        'mmdet3d.core.bbox.structures'
    )

# build_model and build_dataset — moved to mmengine in new versions
import mmdet3d.models as _m3d_models
import mmdet3d.datasets as _m3d_datasets

if not hasattr(_m3d_models, 'build_model'):
    from mmdet.registry import MODELS as _M
    import mmdet3d.registry
    def _build_model(cfg, *args, **kwargs):
        # Sync registries before building (lazy modules may have registered)
        for _name, _obj in _M._module_dict.items():
            if _name not in mmdet3d.registry.MODELS._module_dict:
                mmdet3d.registry.MODELS.register_module(name=_name, module=_obj, force=True)
        return mmdet3d.registry.MODELS.build(cfg)
    _m3d_models.build_model = _build_model

if not hasattr(_m3d_datasets, 'build_dataset'):
    from mmdet.registry import DATASETS as _DS_MMDET
    import mmdet3d.registry as _m3d_reg
    def _build_dataset(cfg, *args, **kwargs):
        # Sync registries lazily
        for _name, _obj in _DS_MMDET._module_dict.items():
            if _name not in _m3d_reg.DATASETS._module_dict:
                _m3d_reg.DATASETS.register_module(name=_name, module=_obj, force=True)
        return _m3d_reg.DATASETS.build(cfg)
    _m3d_datasets.build_dataset = _build_dataset

# Re-apply mmdet compat patches (mmdet3d import may have loaded real mmdet.models,
# overwriting our mock attributes)
from mmdet.registry import MODELS as _MODELS
from mmdet.registry import TASK_UTILS as _TASK_UTILS

if not hasattr(mmdet.models, 'DETECTORS'):
    mmdet.models.DETECTORS = _MODELS
if not hasattr(mmdet.models, 'HEADS'):
    mmdet.models.HEADS = _MODELS

if not hasattr(mmdet.models, 'builder'):
    mmdet.models.builder = types.ModuleType('mmdet.models.builder')
    mmdet.models.builder.build_loss = _MODELS.build

if not hasattr(mmdet.models, 'utils'):
    mmdet.models.utils = types.ModuleType('mmdet.models.utils')
    mmdet.models.utils.build_transformer = _MODELS.build
    mmdet.models.utils.builder = types.ModuleType('mmdet.models.utils.builder')
    mmdet.models.utils.builder.TRANSFORMER = _MODELS

if not hasattr(mmdet.models, 'dense_heads'):
    mmdet.models.dense_heads = types.ModuleType('mmdet.models.dense_heads')
    mmdet.models.dense_heads.DETRHead = nn.Module

# Re-apply mmdet.core bbox compat
if not hasattr(mmdet.core, 'bbox'):
    mmdet.core.bbox = types.ModuleType('mmdet.core.bbox')
if not hasattr(mmdet.core.bbox, 'builder'):
    mmdet.core.bbox.builder = types.ModuleType('mmdet.core.bbox.builder')
    mmdet.core.bbox.builder.BBOX_ASSIGNERS = _TASK_UTILS
    mmdet.core.bbox.builder.BBOX_CODERS = _TASK_UTILS
if not hasattr(mmdet.core.bbox, 'match_costs'):
    mmdet.core.bbox.match_costs = types.ModuleType('mmdet.core.bbox.match_costs')
    mmdet.core.bbox.match_costs.build_match_cost = _TASK_UTILS.build
    mmdet.core.bbox.match_costs.builder = types.ModuleType('mmdet.core.bbox.match_costs.builder')
    mmdet.core.bbox.match_costs.builder.MATCH_COST = _TASK_UTILS
if not hasattr(mmdet.core.bbox, 'assigners'):
    mmdet.core.bbox.assigners = types.ModuleType('mmdet.core.bbox.assigners')
    mmdet.core.bbox.assigners.BaseAssigner = object
    mmdet.core.bbox.assigners.AssignResult = type('AssignResult', (), {})
if not hasattr(mmdet.core.bbox, 'BaseBBoxCoder'):
    mmdet.core.bbox.BaseBBoxCoder = object

# Re-apply mmdet.datasets compat
if not hasattr(mmdet.datasets, 'DATASETS'):
    from mmdet.registry import DATASETS as _DS
    mmdet.datasets.DATASETS = _DS
if not hasattr(mmdet.datasets, 'builder'):
    mmdet.datasets.builder = types.ModuleType('mmdet.datasets.builder')
    sys.modules['mmdet.datasets.builder'] = mmdet.datasets.builder
    from mmdet.registry import TRANSFORMS as _TF
    mmdet.datasets.builder.PIPELINES = _TF
    mmdet.datasets.builder.worker_init_fn = mmdet.datasets.builder.worker_init_fn \
        if hasattr(mmdet.datasets.builder, 'worker_init_fn') else (lambda *a, **kw: None)
if not hasattr(mmdet.datasets, 'pipelines'):
    mmdet.datasets.pipelines = types.ModuleType('mmdet.datasets.pipelines')
    sys.modules['mmdet.datasets.pipelines'] = mmdet.datasets.pipelines
    mmdet.datasets.pipelines.to_tensor = lambda d: d  # no-op
if not hasattr(mmdet.datasets, 'samplers'):
    mmdet.datasets.samplers = types.ModuleType('mmdet.datasets.samplers')
    sys.modules['mmdet.datasets.samplers'] = mmdet.datasets.samplers
    from torch.utils.data import DistributedSampler
    mmdet.datasets.samplers.DistributedSampler = DistributedSampler
    mmdet.datasets.samplers.DistributedGroupSampler = DistributedSampler

# mmdet.models.builder.BACKBONES (for SparseOCC backbone compat)
if not hasattr(mmdet.models.builder, 'BACKBONES'):
    mmdet.models.builder.BACKBONES = _MODELS


# Register all known transforms into mmengine TRANSFORMS registry
# (mmdet3d 1.4.0 uses mmengine TRANSFORMS, but code is registered in mmdet3d/mmet)
try:
    from mmengine.registry import TRANSFORMS as _ENGINE_TF
    import mmdet3d.datasets.transforms as _mm3d_tf
    # Recursively scan all submodules for transform classes
    def _scan_module(mod, seen=None):
        if seen is None:
            seen = set()
        for _name in dir(mod):
            if _name.startswith('_'):
                continue
            _obj = getattr(mod, _name)
            if isinstance(_obj, type) and hasattr(_obj, '__init__') and _name[0].isupper():
                try:
                    _ENGINE_TF.register_module(module=_obj, force=True)
                except Exception:
                    pass
            elif isinstance(_obj, type(os)) and _obj.__name__.startswith('mmdet3d') and _obj not in seen:
                seen.add(_obj)
                try:
                    _scan_module(_obj, seen)
                except Exception:
                    pass
    _scan_module(_mm3d_tf)
    # Explicitly import formatting transforms (in submodules)
    from mmdet3d.datasets.transforms import formatting as _fmt
    _scan_module(_fmt)
    from mmdet3d.datasets.transforms import loading as _ld
    _scan_module(_ld)
except Exception:
    pass

# Also copy mmdet TRANSFORMS into mmengine TRANSFORMS
try:
    from mmengine.registry import TRANSFORMS as _ENGINE_TF2
    from mmdet.registry import TRANSFORMS as _MMDET_TF
    for _name, _obj in _MMDET_TF._module_dict.items():
        if _name not in _ENGINE_TF2._module_dict:
            _ENGINE_TF2.register_module(name=_name, module=_obj, force=True)
except Exception:
    pass

# Copy mmdet DATASETS -> mmdet3d DATASETS
try:
    from mmdet.registry import DATASETS as _MMDET_DS
    from mmdet3d.registry import DATASETS as _MM3D_DS
    for _name, _obj in _MMDET_DS._module_dict.items():
        if _name not in _MM3D_DS._module_dict:
            _MM3D_DS.register_module(name=_name, module=_obj, force=True)
except Exception:
    pass

# Copy mmdet MODELS -> mmdet3d MODELS (ResNet, FPN etc.)
try:
    import mmdet3d.registry
    _MM3D_MODELS = mmdet3d.registry.MODELS
    from mmdet.registry import MODELS as _MMDET_MODELS
    for _name, _obj in _MMDET_MODELS._module_dict.items():
        if _name not in _MM3D_MODELS._module_dict:
            _MM3D_MODELS.register_module(name=_name, module=_obj, force=True)
except Exception:
    pass

# ============================================================================
# Utility Functions (from old mmcv)
# ============================================================================

# Provide commonly-used old-mmcv utilities
from mmengine.config import Config as Config_
mmcv.Config = Config_

def _dict_action_wrapper(*args, **kwargs):
    """Wrapper for DictAction."""
    import argparse
    class DictAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            d = {}
            if values:
                for item in values:
                    key, sep, val = item.partition('=')
                    d[key] = val
            setattr(namespace, self.dest, d)
    return DictAction

# Ensure DictAction is available
try:
    from mmengine.config import DictAction
except ImportError:
    DictAction = _dict_action_wrapper()


# ============================================================================
# Print compatibility summary
# ============================================================================
def print_compat_info():
    """Print API compatibility information."""
    import mmcv
    import mmdet
    import mmdet3d
    import mmengine
    print(f"Compatibility layer active:")
    print(f"  PyTorch:  {torch.__version__}")
    print(f"  CUDA:     {torch.version.cuda}")
    print(f"  mmengine: {mmengine.__version__}")
    print(f"  mmcv:     {mmcv.__version__}")
    print(f"  mmdet:    {mmdet.__version__}")
    print(f"  mmdet3d:  {mmdet3d.__version__}")
    print(f"  GPU:      {torch.cuda.get_device_name(0)}")
    print(f"  API mode: mmcv 2.x / mmdet 3.x (compat bridge active)")


# Auto-run if executed directly
if __name__ == '__main__':
    print_compat_info()
