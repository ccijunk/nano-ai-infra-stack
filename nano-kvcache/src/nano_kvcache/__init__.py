"""nano_kvcache — process-local two-tier KV cache (L1 LRU + L2 C6 filesystem).

Library, not a service: lives inside the engine process (aibrix_kvcache
"co-locate with worker" topology, root/017 §4). Cross-pod sharing happens
only through the L2 shared filesystem (PVC), never through this process.
"""

from .cache import TwoTierCache
from .l1 import LRUL1
from .l2_fs import FileSystemL2

__all__ = ["TwoTierCache", "LRUL1", "FileSystemL2"]
__version__ = "0.1.0"
