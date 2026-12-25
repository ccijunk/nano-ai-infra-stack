#!/usr/bin/env python3
"""V1a CoVeR candidate for NVIDIA L4: K2 v_split (BV in {64, 32}) breaking the 255 regs/thread wall.

Single-variable discipline:
- Identical K1 kernel, Ring schedule, CHUNK=16, scalar int64 + tile int32 indexing, and tail masking as V0.
- The ONLY change vs V0 (BV=128) is splitting K2's output/state D_v=128 dimension across grid=(BH, 128 // BV).
- Also supports V1b (--num-warps) and V1c (--num-stages) sweeps cleanly via eval_variant.py with frozen K1.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kernel"))
sys.path.insert(0, str(ROOT / "optimization" / "kda_l4"))

from device_backend import DeviceBackend  # noqa: E402
import original_kda_l4 as v0  # noqa: E402

VARIANT_NAME = "v1a_vsplit"
Workspace = v0.Workspace
launch_k1 = v0.launch_k1


def _validate_bv(bv: int) -> None:
    if bv not in (32, 64, 128):
        raise ValueError(f"Unsupported BV={bv}; expected one of (32, 64, 128)")


def launch_k2(
    be: DeviceBackend,
    v: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
    state: torch.Tensor,
    ws: Workspace,
    chunk_start: int,
    num_chunks: int,
    slot_base: int,
    *,
    init_zero: bool,
    bv: int = 64,
    num_warps: int = 8,
    num_stages: int = 2,
) -> Any:
    _validate_bv(bv)
    return v0.launch_k2(
        be,
        v,
        beta,
        out,
        state,
        ws,
        chunk_start,
        num_chunks,
        slot_base,
        init_zero=init_zero,
        bv=bv,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def run_sync_full(
    be: DeviceBackend,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
    state: torch.Tensor,
    ws: Workspace,
    *,
    bv: int = 64,
    num_warps: int = 8,
    num_stages: int = 2,
) -> None:
    _validate_bv(bv)
    v0.run_sync_full(
        be, q, k, v, g, beta, out, state, ws, bv=bv, num_warps=num_warps, num_stages=num_stages
    )


def run_sync_ring(
    be: DeviceBackend,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
    state: torch.Tensor,
    ws: Workspace,
    window_tiles: int,
    *,
    bv: int = 64,
    num_warps: int = 8,
    num_stages: int = 2,
) -> None:
    _validate_bv(bv)
    v0.run_sync_ring(
        be, q, k, v, g, beta, out, state, ws, window_tiles, bv=bv, num_warps=num_warps, num_stages=num_stages
    )


def run_async_ring(
    be: DeviceBackend,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
    state: torch.Tensor,
    ws: Workspace,
    window_tiles: int,
    side_stream: Any,
    events: list[Any],
    *,
    bv: int = 64,
    num_warps: int = 8,
    num_stages: int = 2,
) -> None:
    _validate_bv(bv)
    v0.run_async_ring(
        be,
        q,
        k,
        v,
        g,
        beta,
        out,
        state,
        ws,
        window_tiles,
        side_stream,
        events,
        bv=bv,
        num_warps=num_warps,
        num_stages=num_stages,
    )
