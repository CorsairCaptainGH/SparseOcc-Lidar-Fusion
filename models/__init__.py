# API compatibility bridge for mmcv 1.x -> 2.x
try:
    import compat_mm  # noqa: F401
except ImportError:
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import compat_mm  # noqa: F401

# Import all modules to trigger registration decorators
from .sparseocc_lidar import SparseOccLidar
from .sparseocc_head import SparseOccHeadLidar
from .sparseocc_transformer_lidar import SparseOccLidarTransformer

# Also import shared modules that have registration decorators
from .sparsebev_transformer import SparseBEVTransformer  # noqa: F401
from . import loss_utils  # noqa: F401

__all__ = ['SparseOccLidar', 'SparseOccHeadLidar', 'SparseOccLidarTransformer']

