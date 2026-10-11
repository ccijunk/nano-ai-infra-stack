"""C6 kv_share_format v1.0 wire format: self-describing header + LE payload.

Contract: doc/contracts/kv_share_format.md (frozen 2026-10-07, T5c).
Any change here = contract revision (root line), not a code tweak.
"""

from __future__ import annotations

import struct

import numpy as np

MAGIC = b"NVKV"
VERSION = 1

# dtype byte codes (C6 §3). bf16 has no numpy dtype — stored as raw bf16 bit
# patterns, read back through a uint16 container (torch re-interprets via .view).
DTYPE_CODE = {np.dtype("float32"): 0, np.dtype("float16"): 1}
DTYPE_FROM_CODE = {0: np.dtype("float32"), 1: np.dtype("float16"), 2: np.dtype("uint16")}
BF16_CODE = 2

HEADER_FIXED = 8  # magic(4) + version(1) + dtype(1) + ndim(1) + reserved(1)


class FormatError(ValueError):
    """Malformed header or payload — callers must treat as a cache miss (C6 §4)."""


def encode(arr: np.ndarray) -> bytes:
    """ndarray → C6 file bytes. bf16 must arrive as a uint16 bit-pattern view."""
    dt = arr.dtype
    if dt == np.uint16:
        # uint16 is only ever the bf16 container on this path — declared in C6 §3.
        code = BF16_CODE
    elif dt in DTYPE_CODE:
        code = DTYPE_CODE[dt]
    else:
        raise FormatError(f"unsupported dtype {dt} (C6 §3 allows f32/f16/bf16)")
    if not 1 <= arr.ndim <= 8:
        raise FormatError(f"ndim {arr.ndim} out of contract range 1..8")
    header = MAGIC + struct.pack("<BBBB", VERSION, code, arr.ndim, 0)
    header += struct.pack(f"<{arr.ndim}I", *arr.shape)
    return header + np.ascontiguousarray(arr).tobytes(order="C")


def decode(raw: bytes) -> np.ndarray:
    """C6 file bytes → ndarray (bf16 arrives as uint16 container).

    Returns an array that owns its memory (writable copy) — np.frombuffer
    hands out a read-only view into `raw`, and a caller writing in place
    would crash with a confusing ValueError (issue #4 follow-up).
    """
    if len(raw) < HEADER_FIXED or raw[:4] != MAGIC:
        raise FormatError("bad magic or truncated header")
    version, code, ndim, _reserved = struct.unpack("<BBBB", raw[4:8])
    if version != VERSION:
        raise FormatError(f"unsupported version {version}")
    if not 1 <= ndim <= 8 or len(raw) < HEADER_FIXED + 4 * ndim:
        raise FormatError(f"bad ndim {ndim}")
    dims = struct.unpack(f"<{ndim}I", raw[8 : 8 + 4 * ndim])
    payload = raw[8 + 4 * ndim :]
    dt = DTYPE_FROM_CODE.get(code)
    if dt is None:
        raise FormatError(f"unknown dtype code {code}")
    expected = int(np.prod(dims)) * dt.itemsize
    if len(payload) != expected:
        raise FormatError(f"payload {len(payload)}B != expected {expected}B")
    return np.frombuffer(payload, dtype=dt).reshape(dims).copy()
