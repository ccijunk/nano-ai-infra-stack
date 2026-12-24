#!/usr/bin/env python3
"""V2 Ascend 910B4 KDA kernel: Persistent K1 1D grid (grid = (bh,)) looping over window chunks.

Single variable changed vs original_kda_910b4.py (V0):
  - Replace K1's 2D fine-grained grid `(num_chunks, bh)` (which creates W*BH logical blocks,
    triggering triton-ascend block_batching scalar overhead and ~216 KiB/block CV-workspace)
    with a persistent 1D grid `(bh,)` looping over `num_chunks_in_launch` inside each core.
  - Everything else (9 tl.dot calls, int64 tile offsets, K2, BV=128, W=32, dual streams) is frozen.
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
from original_kda_910b4 import Workspace, launch_k2  # noqa: E402

VARIANT_NAME = "v2_k1_persistent_grid"


@triton.jit
def _k1_prepare_kernel(
    q_ptr,
    k_ptr,
    g_ptr,
    beta_ptr,
    ws_qd_ptr,
    ws_wdown_ptr,
    ws_kdecay_ptr,
    ws_inv_ptr,
    ws_mqk_ptr,
    ws_glast_ptr,
    stride_in_bh,
    stride_in_t,
    stride_beta_bh,
    stride_ws_bh,
    stride_ws_slot,
    stride_mat_bh,
    stride_mat_slot,
    stride_vec_bh,
    stride_vec_slot,
    T,
    chunk_start,
    num_chunks_in_launch,
    slot_base,
    CHUNK_SIZE: tl.constexpr,
    D: tl.constexpr,
):
    pid_bh = tl.program_id(0).to(tl.int64)

    offs_t = tl.arange(0, CHUNK_SIZE).to(tl.int64)
    offs_d = tl.arange(0, D).to(tl.int64)
    strict_lower = offs_t[:, None] > offs_t[None, :]
    inc_lower = offs_t[:, None] >= offs_t[None, :]
    eye = (offs_t[:, None] == offs_t[None, :]).to(tl.float32)

    c0 = chunk_start.to(tl.int64)
    sb = slot_base.to(tl.int64)
    for i in range(num_chunks_in_launch):
        ci = i.to(tl.int64)
        c = c0 + ci
        slot = sb + ci
        t0 = c * CHUNK_SIZE
        t_idx = t0 + offs_t
        mask_t = t_idx < T
        mask_2d = mask_t[:, None]

        in_base = pid_bh * stride_in_bh + t_idx[:, None] * stride_in_t + offs_d[None, :]
        q = tl.load(q_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
        k = tl.load(k_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
        beta = tl.load(beta_ptr + pid_bh * stride_beta_bh + t_idx, mask=mask_t, other=0.0).to(
            tl.float32
        )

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
        mqk = tl.where(inc_lower, qkt, 0.0)

        inv = eye - A
        p = tl.dot(A, A, input_precision="ieee")
        inv = tl.dot(inv, eye + p, input_precision="ieee")
        p = tl.dot(p, p, input_precision="ieee")
        inv = tl.dot(inv, eye + p, input_precision="ieee")
        p = tl.dot(p, p, input_precision="ieee")
        inv = tl.dot(inv, eye + p, input_precision="ieee")

        w_down = tl.dot(inv, beta[:, None] * k_d, input_precision="ieee")

        ws_off = pid_bh * stride_ws_bh + slot * stride_ws_slot + offs_t[:, None] * D + offs_d[None, :]
        tl.store(ws_qd_ptr + ws_off, q_d.to(tl.bfloat16))
        tl.store(ws_wdown_ptr + ws_off, w_down.to(tl.bfloat16))
        tl.store(ws_kdecay_ptr + ws_off, k_decay.to(tl.bfloat16))

        mat_off = (
            pid_bh * stride_mat_bh
            + slot * stride_mat_slot
            + offs_t[:, None] * CHUNK_SIZE
            + offs_t[None, :]
        )
        tl.store(ws_inv_ptr + mat_off, inv.to(tl.bfloat16))
        tl.store(ws_mqk_ptr + mat_off, mqk.to(tl.bfloat16))

        vec_off = pid_bh * stride_vec_bh + slot * stride_vec_slot + offs_d
        tl.store(ws_glast_ptr + vec_off, decay_last)


def launch_k1(
    be: DeviceBackend,
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ws: Workspace,
    chunk_start: int,
    num_chunks: int,
    slot_base: int,
    *,
    multibuffer: bool | None = None,
) -> None:
    bh, t_len, _ = q.shape
    kw = be.launch_kwargs(num_warps=4, multibuffer=multibuffer)
    _k1_prepare_kernel[(bh,)](
        q,
        k,
        g,
        beta,
        ws.qd,
        ws.wdown,
        ws.kdecay,
        ws.inv,
        ws.mqk,
        ws.glast,
        q.stride(0),
        q.stride(1),
        beta.stride(0),
        ws.qd.stride(0),
        ws.qd.stride(1),
        ws.inv.stride(0),
        ws.inv.stride(1),
        ws.glast.stride(0),
        ws.glast.stride(1),
        t_len,
        chunk_start,
        num_chunks,
        slot_base,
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
    num_chunks = math.ceil(q.shape[1] / CHUNK)
    launch_k1(be, q, k, g, beta, ws, 0, num_chunks, 0, multibuffer=multibuffer)
    launch_k2(
        be, v, beta, out, state, ws, 0, num_chunks, 0, init_zero=True, bv=bv, multibuffer=multibuffer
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
    bv: int = 128,
    multibuffer: bool | None = None,
) -> None:
    num_chunks = math.ceil(q.shape[1] / CHUNK)
    num_windows = math.ceil(num_chunks / window_tiles)
    for w in range(num_windows):
        chunk_start = w * window_tiles
        cur_chunks = min(window_tiles, num_chunks - chunk_start)
        slot_base = (w & 1) * window_tiles
        launch_k1(be, q, k, g, beta, ws, chunk_start, cur_chunks, slot_base, multibuffer=multibuffer)
        launch_k2(
            be,
            v,
            beta,
            out,
            state,
            ws,
            chunk_start,
            cur_chunks,
            slot_base,
            init_zero=(w == 0),
            bv=bv,
            multibuffer=multibuffer,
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
    bv: int = 128,
    multibuffer: bool | None = None,
) -> None:
    num_chunks = math.ceil(q.shape[1] / CHUNK)
    num_windows = math.ceil(num_chunks / window_tiles)
    main = be.current_stream()
    fork = events[2 * num_windows]
    fork.record(main)
    side_stream.wait_event(fork)
    for w in range(num_windows):
        chunk_start = w * window_tiles
        cur_chunks = min(window_tiles, num_chunks - chunk_start)
        slot_base = (w & 1) * window_tiles
        with be.stream_ctx(side_stream):
            if w >= 2:
                side_stream.wait_event(events[num_windows + w - 2])
            launch_k1(
                be, q, k, g, beta, ws, chunk_start, cur_chunks, slot_base, multibuffer=multibuffer
            )
            events[w].record(side_stream)
        main.wait_event(events[w])
        launch_k2(
            be,
            v,
            beta,
            out,
            state,
            ws,
            chunk_start,
            cur_chunks,
            slot_base,
            init_zero=(w == 0),
            bv=bv,
            multibuffer=multibuffer,
        )
        events[num_windows + w].record(main)
    main.wait_event(events[num_windows - 1])
