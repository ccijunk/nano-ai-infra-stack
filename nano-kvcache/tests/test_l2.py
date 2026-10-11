"""V3/V4: L2 filesystem roundtrip across instances, atomic write, corrupt files."""

import numpy as np

from nano_kvcache import FileSystemL2
from nano_kvcache.format import FormatError, decode, encode


def test_v3_roundtrip_across_unshared_instances(tmp_path):
    writer = FileSystemL2(tmp_path)
    reader = FileSystemL2(tmp_path)  # no shared memory — only the directory
    arr = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    writer.put("nano-model", 0xDEADBEEF, arr)
    assert reader.exists("nano-model", 0xDEADBEEF)
    back = reader.get("nano-model", 0xDEADBEEF)
    assert back is not None and np.array_equal(back, arr) and back.dtype == arr.dtype


def test_v3_f16_and_u16_container_roundtrip(tmp_path):
    l2 = FileSystemL2(tmp_path)
    f16 = np.array([[1.5, -2.25]], dtype=np.float16)
    l2.put("m", 1, f16)
    assert np.array_equal(l2.get("m", 1), f16)
    # uint16 = declared bf16 container (C6 §3): bytes preserved verbatim
    bits = np.array([15360, 48000], dtype=np.uint16)  # bf16 1.0 / -6.5 patterns
    l2.put("m", 2, bits)
    assert np.array_equal(l2.get("m", 2), bits)


def test_v4_atomic_write_leaves_no_tmp(tmp_path):
    l2 = FileSystemL2(tmp_path)
    l2.put("m", 7, np.ones((2, 2), dtype=np.float32))
    assert list((tmp_path / "m").glob("*.tmp")) == []
    assert (tmp_path / "m" / f"{7:016x}.bin").is_file()


def test_v4_corrupt_file_is_miss_not_crash(tmp_path):
    l2 = FileSystemL2(tmp_path)
    (tmp_path / "m").mkdir(parents=True)
    (tmp_path / "m" / f"{8:016x}.bin").write_bytes(b"XXXXjunk")
    (tmp_path / "m" / f"{9:016x}.bin").write_bytes(encode(np.ones(2, dtype=np.float32))[:6])  # truncated
    (tmp_path / "m" / f"{10:016x}.bin").write_bytes(b"NVKV\xff" + b"\x00" * 32)  # bad version
    for h in (8, 9, 10):
        assert l2.get("m", h) is None
    assert l2.get("m", 11) is None  # absent file too


def test_format_rejects_unsupported_dtype():
    import pytest

    with pytest.raises(FormatError):
        encode(np.ones(2, dtype=np.int64))


def test_decode_returns_writable_copy():
    # issue #4 follow-up: np.frombuffer handed out a read-only view; callers
    # writing in place (engine seam mutates block buffers) would crash.
    raw = encode(np.ones((2, 2), dtype=np.float32))
    arr = decode(raw)
    assert arr.flags.writeable
    arr[0, 0] = 5.0  # must not raise
    assert arr[0, 0] == 5.0


def test_v5_concurrent_publishers_never_publish_garbage(tmp_path):
    """issue #4 negative carrier: two OS processes racing the same hashes on
    the shared dir publish only ever-valid blocks (unique tmp names) and leave
    no .tmp residue."""
    import multiprocessing as mp

    def worker(root, fill):
        l2 = FileSystemL2(root)
        for _ in range(30):
            for i in range(20):
                l2.put("m", 0xC0DE0000 + i, np.full((2, 3), fill + i, dtype=np.float32))

    procs = [mp.Process(target=worker, args=(tmp_path, 100 * (p + 1))) for p in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, "worker crashed"

    l2 = FileSystemL2(tmp_path)
    for i in range(20):
        back = l2.get("m", 0xC0DE0000 + i)
        assert back is not None, f"hash {i} published unreadable"
        # last-writer-wins per hash: every byte from ONE complete writer,
        # never interleaved garbage
        assert np.all((back == 100 + i) | (back == 200 + i)), i
    assert list(tmp_path.rglob("*.tmp")) == []
