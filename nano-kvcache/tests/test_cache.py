"""V5: two-tier flow, backfill, stats; put() boundary duck-typing."""

import numpy as np

from nano_kvcache import FileSystemL2, LRUL1, TwoTierCache


def make(tmp_path, cap_bytes=4 * 16, **kw):
    return TwoTierCache(LRUL1(cap_bytes), FileSystemL2(tmp_path), **kw)


def test_v5_l1_hit_and_l2_backfill(tmp_path):
    cache = make(tmp_path)
    arr = np.ones((2, 2), dtype=np.float32)
    cache.put([100], [arr])
    # fresh empty L1 (big enough to backfill) forces the get down to L2
    cache2 = TwoTierCache(LRUL1(4 * arr.nbytes), cache._l2, model_id=cache._model_id)
    back = cache2.get([100])
    assert back[0] is not None and np.array_equal(back[0], arr)
    assert cache2.stats()["hits_l2"] == 1
    again = cache2.get([100])  # backfilled → now an L1 hit
    assert np.array_equal(again[0], arr)
    assert cache2.stats()["hits_l1"] == 1


def test_v5_double_miss_returns_none(tmp_path):
    cache = make(tmp_path)
    assert cache.get([404]) == [None]
    assert cache.stats()["misses"] == 1


def test_v5_capacity_and_stats_fields(tmp_path):
    cache = make(tmp_path, cap_bytes=4096)
    assert cache.capacity_bytes() == 4096
    cache.put([1, 2], [np.ones(2, dtype=np.float32), np.ones(2, dtype=np.float32)])
    s = cache.stats()
    assert s["puts"] == 2 and s["bytes_stored"] == 2 * 8 and s["misses"] == 0


def test_put_accepts_torch_like_rejects_bytes(tmp_path):
    cache = make(tmp_path)

    class FakeTorchTensor:  # duck-type the torch seam without importing torch
        def __init__(self, arr):
            self._arr = arr

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    arr = np.full(4, 2.0, dtype=np.float32)
    cache.put([22], [FakeTorchTensor(arr)])
    assert np.array_equal(cache.get([22])[0], arr)
    # bytes carry no C6 dtype → skipped, batch keeps going
    cache.put([23, 24], [b"raw-bytes", arr])
    assert cache.get([23]) == [None]
    assert cache.get([24])[0] is not None


def test_put_skips_unsupported_payload(tmp_path):
    cache = make(tmp_path)
    cache.put([31, 32], [np.ones(2, dtype=np.float32), 12345])  # int is not a block
    assert cache.get([31])[0] is not None
    assert cache.get([32]) == [None]


def test_model_id_scopes_l2_namespace(tmp_path):
    a = make(tmp_path, model_id="model-a")
    b = make(tmp_path, model_id="model-b")
    a.put([1], [np.zeros(2, dtype=np.float32)])
    assert b.get([1]) == [None]  # same hash, different model → isolated
    assert a.get([1])[0] is not None
