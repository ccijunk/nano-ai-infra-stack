#!/usr/bin/env python3
"""V5 Ascend 910B4 KDA kernel: Single-kernel fused K1+K2 (zero Workspace, 1 launch, 0 Events).

Single variable changed vs kda_910b4_v3.py (V3):
  - Since V3's persistent K1 and K2 share the exact same `grid = (bh,)` and chunk loop,
    fuse K1 and K2 into one persistent kernel `_kda_fused_k1k2_kernel[(bh,)]`.
  - Eliminates 100% of Workspace HBM/L2 traffic (13,824 B write + 13,824 B read per chunk-head),
    all cross-window S reloads, and all multi-window host launches / dual-stream Events.
  - Preserves V3's scalar int64 base pointers + native int32 tile offsets and exact t < T tail mask.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kernel"))
sys.path.insert(0, str(ROOT / "optimization" / "kda_910b4"))

from bench_spec import CHUNK, HEAD_DIM  # noqa: E402
from device_backend import DeviceBackend  # noqa: E402
from kda_910b4_v3 import Workspace, launch_k1, launch_k2  # noqa: E402

VARIANT_NAME = "v5_fused_k1k2_zero_ws"


@triton.jit
def _kda_fused_k1k2_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    out_ptr,
    state_ptr,
    stride_in_bh,
    stride_in_t,
    stride_beta_bh,
    stride_state_bh,
    T,
    num_chunks,
    CHUNK_SIZE: tl.constexpr,
    D: tl.constexpr,
):
    pid_bh = tl.program_id(0).to(tl.int64)
    in_bh_base = pid_bh * stride_in_bh
    beta_bh_base = pid_bh * stride_beta_bh
    state_bh_base = pid_bh * stride_state_bh

    offs_t = tl.arange(0, CHUNK_SIZE)
    offs_d = tl.arange(0, D)
    in_tile = offs_t[:, None] * stride_in_t + offs_d[None, :]
    state_tile = offs_d[:, None] * D + offs_d[None, :]

    strict_lower = offs_t[:, None] > offs_t[None, :]
    inc_lower = offs_t[:, None] >= offs_t[None, :]
    eye = (offs_t[:, None] == offs_t[None, :]).to(tl.float32)

    S = tl.zeros([D, D], dtype=tl.float32)

    for c in range(num_chunks):
        t0 = c.to(tl.int64) * CHUNK_SIZE
        rem = (T - t0).to(tl.int32)
        mask_t = offs_t < rem
        mask_2d = mask_t[:, None]

        chunk_base = in_bh_base + t0 * stride_in_t
        q = tl.load(q_ptr + chunk_base + in_tile, mask=mask_2d, other=0.0).to(tl.float32)
        k = tl.load(k_ptr + chunk_base + in_tile, mask=mask_2d, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + chunk_base + in_tile, mask=mask_2d, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + chunk_base + in_tile, mask=mask_2d, other=0.0).to(tl.float32)
        beta = tl.load(beta_ptr + beta_bh_base + t0 + offs_t, mask=mask_t, other=0.0).to(tl.float32)

        # --- K1 intra-chunk WY preparation (kept on-chip, zero HBM Workspace) ---
        G = tl.cumsum(g, axis=0)
        g_last = tl.sum(tl.where(offs_t[:, None] == (CHUNK_SIZE - 1), G, 0.0), axis=0)

        exp_G = tl.exp(G)
        exp_neg_G = tl.exp(-G)
        exp_decay_tail = tl.exp(g_last[None, :] - G)
        decay_last = tl.exp(g_last)

        q_d = q * exp_G
        k_d = k * exp_G
        k_u = k * exp_neg_G
        k_decay = k * exp_decay_tail

        kkt = tl.dot(k_d, tl.trans(k_u), input_precision="ieee")
        A = tl.where(strict_lower, beta[:, None] * kkt, 0.0)

        qkt = tl.dot(q_d, tl.trans(k_u), input_precision="ieee")
        mqk = tl.where(inc_lower, qkt, 0.0).to(tl.bfloat16)

        inv = eye - A
        p = tl.dot(A, A, input_precision="ieee")
        inv = tl.dot(inv, eye + p, input_precision="ieee")
        p = tl.dot(p, p, input_precision="ieee")
        inv = tl.dot(inv, eye + p, input_precision="ieee")
        p = tl.dot(p, p, input_precision="ieee")
        inv = tl.dot(inv, eye + p, input_precision="ieee")

        w_down = tl.dot(inv, beta[:, None] * k_d, input_precision="ieee").to(tl.bfloat16)

        # --- K2 recurrence (immediate consumption of on-chip tiles) ---
        v_scaled = (v * beta[:, None]).to(tl.bfloat16)
        u = tl.dot(inv.to(tl.bfloat16), v_scaled)
        S_bf16 = S.to(tl.bfloat16)
        v_new = u - tl.dot(w_down, S_bf16)
        v_new_bf16 = v_new.to(tl.bfloat16)
        o = tl.dot(q_d.to(tl.bfloat16), S_bf16) + tl.dot(mqk, v_new_bf16)

        tl.store(out_ptr + chunk_base + in_tile, o.to(tl.bfloat16), mask=mask_2d)
        S = S * decay_last[:, None] + tl.dot(tl.trans(k_decay.to(tl.bfloat16)), v_new_bf16)

    tl.store(state_ptr + state_bh_base + state_tile, S)


def _run_fused(
    be: DeviceBackend,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
    state: torch.Tensor,
    *,
    multibuffer: bool | None = None,
) -> None:
    bh, t_len, _ = q.shape
    num_chunks = math.ceil(t_len / CHUNK)
    kw = be.launch_kwargs(num_warps=8, num_stages=2, multibuffer=multibuffer)
    _kda_fused_k1k2_kernel[(bh,)](
        q,
        k,
        v,
        g,
        beta,
        out,
        state,
        q.stride(0),
        q.stride(1),
        beta.stride(0),
        state.stride(0),
        t_len,
        num_chunks,
        CHUNK_SIZE=CHUNK,
        D=HEAD_DIM,
        **kw,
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
    bv: int = 128,
    multibuffer: bool | None = None,
) -> None:
    _run_fused(be, q, k, v, g, beta, out, state, multibuffer=multibuffer)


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
    bv: int = 128,
    multibuffer: bool | None = None,
) -> None:
    _run_fused(be, q, k, v, g, beta, out, state, multibuffer=multibuffer)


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
    bv: int = 128,
    multibuffer: bool | None = None,
) -> None:
    _run_fused(be, q, k, v, g, beta, out, state, multibuffer=multibuffer)
