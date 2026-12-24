#!/usr/bin/env python3
"""V3 Ascend 910B4 KDA kernel: Scalar int64 base pointers + native int32 tile offsets (on V2).

Single variable changed vs kda_910b4_v2.py (V2):
  - Compute global head/chunk/slot base pointers as SCALAR int64 (100% immune to INT32 overflow
    even at T >= 1M), while keeping 2D tile index grids `offs_t`, `offs_dk`, `offs_dv` as native
    int32 to eliminate Da Vinci AIV 64-bit vector-to-scalar address arithmetic degradation.
  - Everything else (persistent K1 grid=(bh,), 9 tl.dot calls, BV=128, W=32, dual streams) frozen.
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
from original_kda_910b4 import Workspace  # noqa: E402

VARIANT_NAME = "v3_scalar_i64_tile_i32"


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
    in_bh_base = pid_bh * stride_in_bh
    beta_bh_base = pid_bh * stride_beta_bh
    ws_bh_base = pid_bh * stride_ws_bh
    mat_bh_base = pid_bh * stride_mat_bh
    vec_bh_base = pid_bh * stride_vec_bh

    # Native int32 intra-tile offsets (avoids Da Vinci AIV 64-bit scalarization)
    offs_t = tl.arange(0, CHUNK_SIZE)
    offs_d = tl.arange(0, D)
    in_tile = offs_t[:, None] * stride_in_t + offs_d[None, :]
    ws_tile = offs_t[:, None] * D + offs_d[None, :]
    mat_tile = offs_t[:, None] * CHUNK_SIZE + offs_t[None, :]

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
        rem = (T - t0).to(tl.int32)
        mask_t = offs_t < rem
        mask_2d = mask_t[:, None]

        # Single scalar int64 pointer advance + int32 tile offset
        in_chunk_base = in_bh_base + t0 * stride_in_t
        q = tl.load(q_ptr + in_chunk_base + in_tile, mask=mask_2d, other=0.0).to(tl.float32)
        k = tl.load(k_ptr + in_chunk_base + in_tile, mask=mask_2d, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + in_chunk_base + in_tile, mask=mask_2d, other=0.0).to(tl.float32)
        beta = tl.load(beta_ptr + beta_bh_base + t0 + offs_t, mask=mask_t, other=0.0).to(tl.float32)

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

        ws_base = ws_bh_base + slot * stride_ws_slot
        tl.store(ws_qd_ptr + ws_base + ws_tile, q_d.to(tl.bfloat16))
        tl.store(ws_wdown_ptr + ws_base + ws_tile, w_down.to(tl.bfloat16))
        tl.store(ws_kdecay_ptr + ws_base + ws_tile, k_decay.to(tl.bfloat16))

        mat_base = mat_bh_base + slot * stride_mat_slot
        tl.store(ws_inv_ptr + mat_base + mat_tile, inv.to(tl.bfloat16))
        tl.store(ws_mqk_ptr + mat_base + mat_tile, mqk.to(tl.bfloat16))

        vec_base = vec_bh_base + slot * stride_vec_slot
        tl.store(ws_glast_ptr + vec_base + offs_d, decay_last)


@triton.jit
def _k2_recurrence_kernel(
    v_ptr,
    beta_ptr,
    out_ptr,
    state_ptr,
    ws_qd_ptr,
    ws_wdown_ptr,
    ws_kdecay_ptr,
    ws_inv_ptr,
    ws_mqk_ptr,
    ws_glast_ptr,
    stride_in_bh,
    stride_in_t,
    stride_beta_bh,
    stride_state_bh,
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
    init_zero: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    D: tl.constexpr,
    BV: tl.constexpr,
):
    pid_bh = tl.program_id(0).to(tl.int64)
    pid_v = tl.program_id(1).to(tl.int64)

    in_bh_base = pid_bh * stride_in_bh
    beta_bh_base = pid_bh * stride_beta_bh
    state_bh_base = pid_bh * stride_state_bh
    ws_bh_base = pid_bh * stride_ws_bh
    mat_bh_base = pid_bh * stride_mat_bh
    vec_bh_base = pid_bh * stride_vec_bh

    # Native int32 intra-tile offsets
    offs_t = tl.arange(0, CHUNK_SIZE)
    offs_dk = tl.arange(0, D)
    offs_dv = pid_v.to(tl.int32) * BV + tl.arange(0, BV)

    state_tile = offs_dk[:, None] * D + offs_dv[None, :]
    v_tile = offs_t[:, None] * stride_in_t + offs_dv[None, :]
    ws_tile = offs_t[:, None] * D + offs_dk[None, :]
    mat_tile = offs_t[:, None] * CHUNK_SIZE + offs_t[None, :]

    if init_zero:
        S = tl.zeros([D, BV], dtype=tl.float32)
    else:
        S = tl.load(state_ptr + state_bh_base + state_tile)

    c0 = chunk_start.to(tl.int64)
    sb = slot_base.to(tl.int64)
    for i in range(num_chunks_in_launch):
        ci = i.to(tl.int64)
        c = c0 + ci
        slot = sb + ci
        t0 = c * CHUNK_SIZE
        rem = (T - t0).to(tl.int32)
        mask_t = offs_t < rem
        mask_2d = mask_t[:, None]

        v_chunk_base = in_bh_base + t0 * stride_in_t
        v = tl.load(v_ptr + v_chunk_base + v_tile, mask=mask_2d, other=0.0).to(tl.float32)
        beta = tl.load(beta_ptr + beta_bh_base + t0 + offs_t, mask=mask_t, other=0.0).to(tl.float32)

        ws_base = ws_bh_base + slot * stride_ws_slot
        q_d = tl.load(ws_qd_ptr + ws_base + ws_tile)
        w_down = tl.load(ws_wdown_ptr + ws_base + ws_tile)
        k_decay = tl.load(ws_kdecay_ptr + ws_base + ws_tile)

        mat_base = mat_bh_base + slot * stride_mat_slot
        inv = tl.load(ws_inv_ptr + mat_base + mat_tile)
        mqk = tl.load(ws_mqk_ptr + mat_base + mat_tile)

        vec_base = vec_bh_base + slot * stride_vec_slot
        decay_last = tl.load(ws_glast_ptr + vec_base + offs_dk)

        v_scaled = (v * beta[:, None]).to(tl.bfloat16)
        u = tl.dot(inv, v_scaled)
        S_bf16 = S.to(tl.bfloat16)
        v_new = u - tl.dot(w_down, S_bf16)
        o = tl.dot(q_d, S_bf16) + tl.dot(mqk, v_new.to(tl.bfloat16))

        tl.store(out_ptr + v_chunk_base + v_tile, o.to(tl.bfloat16), mask=mask_2d)
        S = S * decay_last[:, None] + tl.dot(tl.trans(k_decay), v_new.to(tl.bfloat16))

    tl.store(state_ptr + state_bh_base + state_tile, S)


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
    bv: int = 128,
    multibuffer: bool | None = None,
) -> None:
    bh, t_len, _ = v.shape
    assert HEAD_DIM % bv == 0
    kw = be.launch_kwargs(num_warps=8, num_stages=2, multibuffer=multibuffer)
    _k2_recurrence_kernel[(bh, HEAD_DIM // bv)](
        v,
        beta,
        out,
        state,
        ws.qd,
        ws.wdown,
        ws.kdecay,
        ws.inv,
        ws.mqk,
        ws.glast,
        v.stride(0),
        v.stride(1),
        beta.stride(0),
        state.stride(0),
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
        init_zero=init_zero,
        CHUNK_SIZE=CHUNK,
        D=HEAD_DIM,
        BV=bv,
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
