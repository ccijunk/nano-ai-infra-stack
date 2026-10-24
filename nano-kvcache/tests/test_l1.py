"""V1/V2: LRU eviction order, refresh-on-hit, byte accounting (DESIGN §5)."""

import numpy as np
import pytest

from nano_kvcache.l1 import LRUL1


def blk(shape=(2, 3), dtype=np.float32):
    return np.ones(shape, dtype=dtype)


def test_v1_evicts_oldest_when_full():
    l1 = LRUL1(capacity_bytes=2 * blk().nbytes)
    assert l1.put(1, blk()) and l1.put(2, blk())
    assert l1.put(3, blk())  # evicts hash 1 (oldest)
    assert l1.get(1) is None
    assert l1.get(2) is not None and l1.get(3) is not None
    assert l1.evictions == 1


def test_v1_hit_refreshes_recency():
    l1 = LRUL1(capacity_bytes=2 * blk().nbytes)
    l1.put(1, blk())
    l1.put(2, blk())
    assert l1.get(1) is not None  # touch → 1 becomes newest
    assert l1.put(3, blk())  # evicts 2, keeps 1
    assert l1.get(2) is None
    assert l1.get(1) is not None and l1.get(3) is not None


def test_v2_capacity_constant_and_accounting():
    l1 = LRUL1(capacity_bytes=4 * blk().nbytes)
    assert l1.capacity_bytes() == 4 * blk().nbytes
    for h in (1, 2, 3, 4):
        l1.put(h, blk())
    assert l1.bytes_used() == 4 * blk().nbytes
    assert l1.evictions == 0
    l1.put(5, blk())  # full → evict 1
    assert l1.bytes_used() == 4 * blk().nbytes
    assert l1.evictions == 1


def test_v2_oversized_block_rejected():
    l1 = LRUL1(capacity_bytes=blk().nbytes)
    big = np.ones((8, 8), dtype=np.float32)
    assert l1.put(9, big) is False
    assert l1.get(9) is None


# issue #7: re-put of a live key with a DIFFERENT size — the replace path must
# resize the byte accounting (grow in place without eviction; shrink frees room).
def test_same_key_reput_with_new_size_resizes_accounting():
    l1 = LRUL1(capacity_bytes=4 * blk().nbytes)  # 96 bytes
    l1.put(1, blk())  # 24
    l1.put(2, blk())  # 24 → used 48
    bigger = np.ones((4, 4), dtype=np.float32)  # 64
    assert l1.put(2, bigger)  # 48 - 24 + 64 = 88 ≤ 96 → in place, no eviction
    assert l1.get(2) is bigger
    assert l1.bytes_used() == blk().nbytes + bigger.nbytes
    assert l1.evictions == 0
    smaller = np.ones((1, 2), dtype=np.float32)  # 8
    assert l1.put(2, smaller)  # 24 + 8 = 32
    assert l1.get(2) is smaller
    assert l1.bytes_used() == blk().nbytes + smaller.nbytes
    assert l1.evictions == 0


def test_invalid_capacity():
    with pytest.raises(ValueError):
        LRUL1(capacity_bytes=0)
