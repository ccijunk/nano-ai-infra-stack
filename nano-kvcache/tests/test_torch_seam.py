"""LV1-b: real torch bf16 block through the full C6 roundtrip (engine:vllm host).

Skipped automatically on hosts without torch (py312-slim LV1-a).
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nano_kvcache import FileSystemL2, LRUL1, TwoTierCache  # noqa: E402


def test_bf16_block_roundtrip_via_uint16_container(tmp_path):
    cache = TwoTierCache(LRUL1(1 << 20), FileSystemL2(tmp_path))
    block = torch.randn(2, 2, 4, 2, 2, dtype=torch.bfloat16)  # [2, L, B, H, D]
    cache.put([7], [block])
    got = cache.get([7])[0]
    assert isinstance(got, np.ndarray) and got.dtype == np.uint16  # C6 §3 container
    assert got.shape == block.shape
    back = torch.from_numpy(got).view(torch.bfloat16)
    assert torch.equal(back, block)  # bit-exact bf16 roundtrip


def test_f32_torch_block_roundtrip(tmp_path):
    cache = TwoTierCache(LRUL1(1 << 20), FileSystemL2(tmp_path))
    block = torch.randn(2, 3, dtype=torch.float32)
    cache.put([8], [block])
    got = cache.get([8])[0]
    assert got.dtype == np.float32
    assert np.array_equal(got, block.numpy())
