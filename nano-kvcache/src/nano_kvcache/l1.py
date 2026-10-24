"""L1: process-local LRU tier (aibrix l1/eviction_policy/lru.py isomorph).

Capacity is byte-based; hit refresh recency (OrderedDict move_to_end).

Single-threaded by contract (issue #7): no internal locking — the OrderedDict
and byte counter are not safe under concurrent mutation; the owner (engine
event-loop thread) must synchronize externally if it ever shares an instance.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np


class LRUL1:
    def __init__(self, capacity_bytes: int) -> None:
        if capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be positive")
        self._capacity = capacity_bytes
        self._entries: OrderedDict[int, np.ndarray] = OrderedDict()
        self._bytes_used = 0
        self.evictions = 0

    def capacity_bytes(self) -> int:
        return self._capacity

    def _nbytes(self, arr: np.ndarray) -> int:
        return int(arr.nbytes)

    def put(self, h: int, arr: np.ndarray) -> bool:
        """Insert/refresh; evict LRU as needed. False = still does not fit."""
        size = self._nbytes(arr)
        if size > self._capacity:
            return False
        if h in self._entries:  # refresh in place, replace payload
            self._bytes_used -= self._nbytes(self._entries.pop(h))
        while self._bytes_used + size > self._capacity:
            _, evicted = self._entries.popitem(last=False)  # oldest
            self._bytes_used -= self._nbytes(evicted)
            self.evictions += 1
        self._entries[h] = arr
        self._bytes_used += size
        return True

    def get(self, h: int) -> np.ndarray | None:
        arr = self._entries.get(h)
        if arr is not None:
            self._entries.move_to_end(h)
        return arr

    def bytes_used(self) -> int:
        return self._bytes_used
