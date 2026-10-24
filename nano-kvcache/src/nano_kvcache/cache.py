"""TwoTierCache: L1→L2 orchestration (aibrix cache_manager.py isomorph).

get:  L1 hit → return; L2 hit → backfill L1 → return; both miss → None.
put:  L1 + L2 write-through, synchronous (kv_offload.py "整块粒度同步语义").

Shape-compatible with nano-vllm KVOffloadTier (structural subtyping — this
package never imports nano-vllm). Boundary seam: numpy arrays pass through;
torch tensors are copied to CPU (bf16 via the C6 §3 uint16 bit-pattern
container) when torch is present in the host process.

Single-threaded by contract (issue #7): no internal locking — the instance is
owned by one engine event-loop thread; concurrent callers must synchronize
externally (counters and the L1 OrderedDict are not safe under mutation races).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .l1 import LRUL1
from .l2_fs import FileSystemL2

try:  # optional host dependency: engine process always has torch, slim does not
    import torch
except ImportError:  # pragma: no cover
    torch = None


def _to_numpy(block: Any) -> np.ndarray | None:
    """Single conversion seam for put(). Returns None for unsupported input.

    C6 §3 dtype table has no raw-byte code — bytes are NOT accepted; the real
    engine seam passes tensors/views only (kv_offload.py blocks: list[Any]).
    """
    if isinstance(block, np.ndarray):
        return block
    if torch is not None and isinstance(block, torch.Tensor):
        t = block.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            # numpy has no bf16 (TypeError on .numpy()) — bit-pattern container
            # view via int16 (numpy-solid), reinterpreted as uint16 (C6 §3).
            t = t.view(torch.int16)
        return t.numpy().view(np.uint16) if t.dtype == torch.int16 else t.numpy()
    detach = getattr(block, "detach", None)  # duck-typed torch-like (tests)
    if detach is not None:
        return detach().cpu().numpy()
    return None


class TwoTierCache:
    def __init__(self, l1: LRUL1, l2: FileSystemL2 | None = None,
                 model_id: str = "default") -> None:
        self._l1 = l1
        self._l2 = l2
        self._model_id = model_id
        self.hits_l1 = 0
        self.hits_l2 = 0
        self.misses = 0
        self.puts = 0
        # cumulative L1 write volume (re-putting a key counts again — it is a
        # write, not a footprint; live footprint is l1.bytes_used()). Blocks
        # L1 rejected (oversized) are not bookkept here (issue #7).
        self.bytes_written = 0

    def put(self, block_hashes: list[int], blocks: list[Any]) -> None:
        for h, block in zip(block_hashes, blocks):
            arr = _to_numpy(block)
            if arr is None:
                continue  # unsupported payload: skip, keep the batch going
            l1_stored = self._l1.put(h, arr)
            if self._l2 is not None:
                self._l2.put(self._model_id, h, arr)
            if not l1_stored:
                continue  # oversized: L1 rejected — not a put (L2 still got the write)
            self.puts += 1
            self.bytes_written += int(arr.nbytes)

    def get(self, block_hashes: list[int]) -> list[Any | None]:
        out: list[Any | None] = []
        for h in block_hashes:
            arr = self._l1.get(h)
            if arr is not None:
                self.hits_l1 += 1
                out.append(arr)
                continue
            if self._l2 is not None:
                arr = self._l2.get(self._model_id, h)
                if arr is not None:
                    self.hits_l2 += 1
                    self._l1.put(h, arr)  # backfill
                    out.append(arr)
                    continue
            self.misses += 1
            out.append(None)
        return out

    def capacity_bytes(self) -> int:
        return self._l1.capacity_bytes()

    def stats(self) -> dict:
        return {
            "hits_l1": self.hits_l1,
            "hits_l2": self.hits_l2,
            "misses": self.misses,
            "puts": self.puts,
            "evictions": self._l1.evictions,
            "bytes_written": self.bytes_written,
        }
