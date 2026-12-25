#!/usr/bin/env python3
"""V0 Normalized NVIDIA L4 (sm_89) KDA K1/K2 kernel & E0 parity/metadata gate (DESIGN v3).

Improvements over legacy kernel/kda_async_k1_k2_exp.py without changing V0 algorithm:
  - Scalar int64 base pointers + native int32 intra-tile offsets (immune to T > 512K overflow,
    zero 64-bit register bloat)
  - Full t < T tail masking with g=0.0, beta=0.0 zero-masking on out-of-bounds tail tokens
  - Supports arbitrary stride_in_bh / stride_in_t -> zero-copy B=1 [1, T, H, D] addressing
  - Configurable BV, num_warps, num_stages for clean CoVeR V1a/V1b/V1c ablations
  - In-place BF16 input allocation (eliminates 7x FP32 memory spike)
  - Two-tier G1 parity (Tier A pure FP32 K1 glast/inv/w_down 1e-5 + Tier B BF16 5e-3),
    NaN buffer poisoning, causality 0.0, and Triton 3.x compiled metadata + PTX spill audit
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kernel"))
sys.path.insert(0, str(ROOT / "optimization" / "kda_l4"))

from bench_spec import (  # noqa: E402
    CHUNK,
    E0_EDGE_CASES,
    HEAD_DIM,
    SEED,
    TIER_A_FP32_ATOL,
    TIER_A_FP32_RTOL,
    TIER_B_BF16_OUT_MAX,
    TIER_B_BF16_OUT_MEAN,
    TIER_B_BF16_S_MAX,
)
from device_backend import DeviceBackend, inspect_triton_compiled  # noqa: E402

VARIANT_NAME = "v0_l4_baseline"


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
    stride_beta_t,
    stride_ws_bh,
    stride_ws_slot,
    stride_mat_bh,
    stride_mat_slot,
    stride_vec_bh,
    stride_vec_slot,
    T,
    chunk_start,
    slot_base,
    STORE_FP32_WS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    D: tl.constexpr,
):
    pid_c = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)

    c = chunk_start.to(tl.int64) + pid_c
    slot = slot_base.to(tl.int64) + pid_c
    t0 = c * CHUNK_SIZE

    offs_t = tl.arange(0, CHUNK_SIZE)
    offs_d = tl.arange(0, D)
    rem = (T - t0).to(tl.int32)
    mask_t = offs_t < rem
    mask_2d = mask_t[:, None]

    in_base = pid_bh * stride_in_bh + t0 * stride_in_t
    in_tile = offs_t[:, None] * stride_in_t + offs_d[None, :]
    q = tl.load(q_ptr + in_base + in_tile, mask=mask_2d, other=0.0).to(tl.float32)
    k = tl.load(k_ptr + in_base + in_tile, mask=mask_2d, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + in_base + in_tile, mask=mask_2d, other=0.0).to(tl.float32)
    beta_base = pid_bh * stride_beta_bh + t0 * stride_beta_t
    beta = tl.load(beta_ptr + beta_base + offs_t * stride_beta_t, mask=mask_t, other=0.0).to(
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

    strict_lower = offs_t[:, None] > offs_t[None, :]
    inc_lower = offs_t[:, None] >= offs_t[None, :]

    kkt = tl.dot(k_d, tl.trans(k_u), input_precision="ieee")
    A = tl.where(strict_lower, beta[:, None] * kkt, 0.0)

    qkt = tl.dot(q_d, tl.trans(k_u), input_precision="ieee")
    mqk = tl.where(inc_lower, qkt, 0.0)

    eye = (offs_t[:, None] == offs_t[None, :]).to(tl.float32)
    inv = eye - A
    p = tl.dot(A, A, input_precision="ieee")
    inv = tl.dot(inv, eye + p, input_precision="ieee")
    p = tl.dot(p, p, input_precision="ieee")
    inv = tl.dot(inv, eye + p, input_precision="ieee")
    p = tl.dot(p, p, input_precision="ieee")
    inv = tl.dot(inv, eye + p, input_precision="ieee")

    w_down = tl.dot(inv, beta[:, None] * k_d, input_precision="ieee")

    ws_base = pid_bh * stride_ws_bh + slot * stride_ws_slot
    ws_tile = offs_t[:, None] * D + offs_d[None, :]
    mat_base = pid_bh * stride_mat_bh + slot * stride_mat_slot
    mat_tile = offs_t[:, None] * CHUNK_SIZE + offs_t[None, :]
    vec_base = pid_bh * stride_vec_bh + slot * stride_vec_slot

    if STORE_FP32_WS:
        tl.store(ws_qd_ptr + ws_base + ws_tile, q_d)
        tl.store(ws_wdown_ptr + ws_base + ws_tile, w_down)
        tl.store(ws_kdecay_ptr + ws_base + ws_tile, k_decay)
        tl.store(ws_inv_ptr + mat_base + mat_tile, inv)
        tl.store(ws_mqk_ptr + mat_base + mat_tile, mqk)
    else:
        tl.store(ws_qd_ptr + ws_base + ws_tile, q_d.to(tl.bfloat16))
        tl.store(ws_wdown_ptr + ws_base + ws_tile, w_down.to(tl.bfloat16))
        tl.store(ws_kdecay_ptr + ws_base + ws_tile, k_decay.to(tl.bfloat16))
        tl.store(ws_inv_ptr + mat_base + mat_tile, inv.to(tl.bfloat16))
        tl.store(ws_mqk_ptr + mat_base + mat_tile, mqk.to(tl.bfloat16))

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
    stride_out_bh,
    stride_out_t,
    stride_beta_bh,
    stride_beta_t,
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
    out_bh_base = pid_bh * stride_out_bh
    beta_bh_base = pid_bh * stride_beta_bh
    state_bh_base = pid_bh * stride_state_bh
    ws_bh_base = pid_bh * stride_ws_bh
    mat_bh_base = pid_bh * stride_mat_bh
    vec_bh_base = pid_bh * stride_vec_bh

    offs_t = tl.arange(0, CHUNK_SIZE)
    offs_dk = tl.arange(0, D)
    offs_dv = pid_v.to(tl.int32) * BV + tl.arange(0, BV)

    state_tile = offs_dk[:, None] * D + offs_dv[None, :]
    v_tile = offs_t[:, None] * stride_in_t + offs_dv[None, :]
    o_tile = offs_t[:, None] * stride_out_t + offs_dv[None, :]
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

        v_base = in_bh_base + t0 * stride_in_t
        v = tl.load(v_ptr + v_base + v_tile, mask=mask_2d, other=0.0).to(tl.float32)
        beta_base = beta_bh_base + t0 * stride_beta_t
        beta = tl.load(beta_ptr + beta_base + offs_t * stride_beta_t, mask=mask_t, other=0.0).to(
            tl.float32
        )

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
        v_new_bf16 = v_new.to(tl.bfloat16)
        o = tl.dot(q_d, S_bf16) + tl.dot(mqk, v_new_bf16)

        o_base = out_bh_base + t0 * stride_out_t
        tl.store(out_ptr + o_base + o_tile, o.to(tl.bfloat16), mask=mask_2d)
        S = S * decay_last[:, None] + tl.dot(tl.trans(k_decay), v_new_bf16)

    tl.store(state_ptr + state_bh_base + state_tile, S)


@dataclass
class Workspace:
    qd: torch.Tensor
    wdown: torch.Tensor
    kdecay: torch.Tensor
    inv: torch.Tensor
    mqk: torch.Tensor
    glast: torch.Tensor

    @classmethod
    def allocate(
        cls, bh: int, num_slots: int, device: torch.device, dtype: torch.dtype = torch.bfloat16
    ) -> "Workspace":
        return cls(
            qd=torch.empty((bh, num_slots, CHUNK, HEAD_DIM), dtype=dtype, device=device),
            wdown=torch.empty((bh, num_slots, CHUNK, HEAD_DIM), dtype=dtype, device=device),
            kdecay=torch.empty((bh, num_slots, CHUNK, HEAD_DIM), dtype=dtype, device=device),
            inv=torch.empty((bh, num_slots, CHUNK, CHUNK), dtype=dtype, device=device),
            mqk=torch.empty((bh, num_slots, CHUNK, CHUNK), dtype=dtype, device=device),
            glast=torch.empty((bh, num_slots, HEAD_DIM), dtype=torch.float32, device=device),
        )


def make_inputs_inplace_bf16(
    bh: int, t_len: int, device: torch.device, seed: int = SEED, chunk_rows: int = 16384
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate BF16 inputs directly with chunked in-place init (avoids 7x FP32 construction spike)."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    q = torch.empty((bh, t_len, HEAD_DIM), dtype=torch.bfloat16, device=device)
    k = torch.empty((bh, t_len, HEAD_DIM), dtype=torch.bfloat16, device=device)
    v = torch.empty((bh, t_len, HEAD_DIM), dtype=torch.bfloat16, device=device)
    g = torch.empty((bh, t_len, HEAD_DIM), dtype=torch.bfloat16, device=device)
    beta = torch.empty((bh, t_len), dtype=torch.bfloat16, device=device)

    for start in range(0, t_len, chunk_rows):
        end = min(t_len, start + chunk_rows)
        n = end - start
        qf = torch.randn((bh, n, HEAD_DIM), device=device, dtype=torch.float32, generator=gen)
        qf.div_(qf.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        q[:, start:end, :].copy_(qf.to(torch.bfloat16))
        del qf

        kf = torch.randn((bh, n, HEAD_DIM), device=device, dtype=torch.float32, generator=gen)
        kf.div_(kf.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        k[:, start:end, :].copy_(kf.to(torch.bfloat16))
        del kf

        vf = torch.randn((bh, n, HEAD_DIM), device=device, dtype=torch.float32, generator=gen)
        vf.mul_(0.5)
        v[:, start:end, :].copy_(vf.to(torch.bfloat16))
        del vf

        gf = torch.rand((bh, n, HEAD_DIM), device=device, dtype=torch.float32, generator=gen)
        gf.mul_(-0.18).sub_(0.02)
        g[:, start:end, :].copy_(gf.to(torch.bfloat16))
        del gf

        bf = torch.rand((bh, n), device=device, dtype=torch.float32, generator=gen)
        bf.mul_(0.6).add_(0.1)
        beta[:, start:end].copy_(bf.to(torch.bfloat16))
        del bf
    return q, k, v, g, beta


def _extract_bh_t_strides(t: torch.Tensor) -> tuple[int, int, int, int]:
    """Return (bh, T, stride_bh, stride_t) for either [BH, T, D] or zero-copy [1, T, H, D]."""
    if t.ndim == 3:
        return t.shape[0], t.shape[1], t.stride(0), t.stride(1)
    if t.ndim == 4 and t.shape[0] == 1:
        return t.shape[2], t.shape[1], t.stride(2), t.stride(1)
    raise ValueError(f"Unsupported tensor shape {tuple(t.shape)}; expected [BH,T,D] or [1,T,H,D]")


def _extract_beta_strides(beta: torch.Tensor) -> tuple[int, int]:
    if beta.ndim == 2:
        return beta.stride(0), beta.stride(1)
    if beta.ndim == 3 and beta.shape[0] == 1:
        return beta.stride(2), beta.stride(1)
    raise ValueError(f"Unsupported beta shape {tuple(beta.shape)}")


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
    num_warps: int = 4,
    store_fp32_ws: bool = False,
) -> Any:
    bh, t_len, s_bh, s_t = _extract_bh_t_strides(q)
    sb_bh, sb_t = _extract_beta_strides(beta)
    kw = be.launch_kwargs(num_warps=num_warps)
    return _k1_prepare_kernel[(num_chunks, bh)](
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
        s_bh,
        s_t,
        sb_bh,
        sb_t,
        ws.qd.stride(0),
        ws.qd.stride(1),
        ws.inv.stride(0),
        ws.inv.stride(1),
        ws.glast.stride(0),
        ws.glast.stride(1),
        t_len,
        chunk_start,
        slot_base,
        STORE_FP32_WS=store_fp32_ws,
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
    num_warps: int = 8,
    num_stages: int = 2,
) -> Any:
    bh, t_len, s_bh, s_t = _extract_bh_t_strides(v)
    _, _, so_bh, so_t = _extract_bh_t_strides(out)
    sb_bh, sb_t = _extract_beta_strides(beta)
    assert HEAD_DIM % bv == 0
    kw = be.launch_kwargs(num_warps=num_warps, num_stages=num_stages)
    return _k2_recurrence_kernel[(bh, HEAD_DIM // bv)](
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
        s_bh,
        s_t,
        so_bh,
        so_t,
        sb_bh,
        sb_t,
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
    num_warps: int = 8,
    num_stages: int = 2,
) -> None:
    _, t_len, _, _ = _extract_bh_t_strides(q)
    num_chunks = math.ceil(t_len / CHUNK)
    launch_k1(be, q, k, g, beta, ws, 0, num_chunks, 0)
    launch_k2(
        be,
        v,
        beta,
        out,
        state,
        ws,
        0,
        num_chunks,
        0,
        init_zero=True,
        bv=bv,
        num_warps=num_warps,
        num_stages=num_stages,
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
    num_warps: int = 8,
    num_stages: int = 2,
) -> None:
    _, t_len, _, _ = _extract_bh_t_strides(q)
    num_chunks = math.ceil(t_len / CHUNK)
    num_windows = math.ceil(num_chunks / window_tiles)
    for w in range(num_windows):
        chunk_start = w * window_tiles
        cur_chunks = min(window_tiles, num_chunks - chunk_start)
        slot_base = (w & 1) * window_tiles
        launch_k1(be, q, k, g, beta, ws, chunk_start, cur_chunks, slot_base)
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
            num_warps=num_warps,
            num_stages=num_stages,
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
    num_warps: int = 8,
    num_stages: int = 2,
) -> None:
    _, t_len, _, _ = _extract_bh_t_strides(q)
    num_chunks = math.ceil(t_len / CHUNK)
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
            launch_k1(be, q, k, g, beta, ws, chunk_start, cur_chunks, slot_base)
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
            num_warps=num_warps,
            num_stages=num_stages,
        )
        events[num_windows + w].record(main)
    main.wait_event(events[num_windows - 1])


@torch.no_grad()
def kda_token_ref(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    bh, t_len, d = q.shape
    qf, kf, vf, gf, bf = q.float(), k.float(), v.float(), g.float(), beta.float()
    S = torch.zeros((bh, d, d), dtype=torch.float32, device=q.device)
    out = torch.empty((bh, t_len, d), dtype=torch.float32, device=q.device)
    for t in range(t_len):
        alpha = gf[:, t, :].exp()
        S = S * alpha[:, :, None]
        k_t = kf[:, t, :]
        kS = torch.einsum("bd,bde->be", k_t, S)
        delta = vf[:, t, :] - kS
        S = S + (bf[:, t, None] * k_t)[:, :, None] * delta[:, None, :]
        out[:, t, :] = torch.einsum("bd,bde->be", qf[:, t, :], S)
    return out, S


@torch.no_grad()
def k1_fp32_ref(
    q: torch.Tensor, k: torch.Tensor, g: torch.Tensor, beta: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bh, t_len, d = q.shape
    num_chunks = math.ceil(t_len / CHUNK)
    pad = num_chunks * CHUNK - t_len
    qf, kf, gf, bf = q.float(), k.float(), g.float(), beta.float()
    if pad > 0:
        qf = torch.cat([qf, torch.zeros((bh, pad, d), device=q.device)], dim=1)
        kf = torch.cat([kf, torch.zeros((bh, pad, d), device=q.device)], dim=1)
        gf = torch.cat([gf, torch.zeros((bh, pad, d), device=q.device)], dim=1)
        bf = torch.cat([bf, torch.zeros((bh, pad), device=q.device)], dim=1)
    qf = qf.view(bh, num_chunks, CHUNK, d)
    kf = kf.view(bh, num_chunks, CHUNK, d)
    gf = gf.view(bh, num_chunks, CHUNK, d)
    bf = bf.view(bh, num_chunks, CHUNK)

    G = torch.cumsum(gf, dim=2)
    g_last = G[:, :, -1, :]
    decay_last = torch.exp(g_last)
    k_d = kf * torch.exp(G)
    k_u = kf * torch.exp(-G)

    kkt = torch.matmul(k_d, k_u.transpose(-1, -2))
    mask = torch.tril(torch.ones((CHUNK, CHUNK), device=q.device, dtype=torch.bool), diagonal=-1)
    A = torch.where(mask, bf.unsqueeze(-1) * kkt, torch.zeros_like(kkt))
    eye = torch.eye(CHUNK, device=q.device, dtype=torch.float32).view(1, 1, CHUNK, CHUNK)
    inv = eye - A
    p = torch.matmul(A, A)
    inv = torch.matmul(inv, eye + p)
    p = torch.matmul(p, p)
    inv = torch.matmul(inv, eye + p)
    p = torch.matmul(p, p)
    inv = torch.matmul(inv, eye + p)
    w_down = torch.matmul(inv, bf.unsqueeze(-1) * k_d)
    return inv, w_down, decay_last


def run_e0_suite(be: DeviceBackend) -> dict[str, Any]:
    print(f"\n=== E0 L4 Portability, Register/PTX Audit & Two-Tier Parity ({be.kind}: {be.device_name()}) ===")
    q0, k0, v0, g0, b0 = make_inputs_inplace_bf16(4, 256, be.device)
    inv_ref, wdown_ref, glast_ref = k1_fp32_ref(q0, k0, g0, b0)

    # Tier A: pure FP32 K1 intermediate parity at rtol=1e-5, atol=1e-5
    ws_fp32 = Workspace.allocate(4, 16, be.device, dtype=torch.float32)
    launch_k1(be, q0, k0, g0, b0, ws_fp32, 0, 16, 0, store_fp32_ws=True)
    be.synchronize()
    glast_ok = bool(torch.allclose(ws_fp32.glast, glast_ref, rtol=TIER_A_FP32_RTOL, atol=TIER_A_FP32_ATOL))
    inv_ok = bool(torch.allclose(ws_fp32.inv, inv_ref, rtol=TIER_A_FP32_RTOL, atol=TIER_A_FP32_ATOL))
    wdown_ok = bool(torch.allclose(ws_fp32.wdown, wdown_ref, rtol=TIER_A_FP32_RTOL, atol=TIER_A_FP32_ATOL))
    tier_a = {
        "glast_max": (ws_fp32.glast - glast_ref).abs().max().item(),
        "inv_max": (ws_fp32.inv - inv_ref).abs().max().item(),
        "wdown_max": (ws_fp32.wdown - wdown_ref).abs().max().item(),
        "pass": bool(glast_ok and inv_ok and wdown_ok),
    }
    print(
        f"  [Tier A FP32 1e-5] glast={tier_a['glast_max']:.3e} inv={tier_a['inv_max']:.3e} "
        f"wdown={tier_a['wdown_max']:.3e} -> {'PASS' if tier_a['pass'] else 'FAIL'}"
    )
    del ws_fp32

    # Compiled register / SMEM / PTX spill audit for K1 and K2 (BV=128, 64, 32)
    ws_bf16 = Workspace.allocate(4, 16, be.device)
    out0 = torch.empty_like(q0)
    st0 = torch.empty((4, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
    k1_comp = launch_k1(be, q0, k0, g0, b0, ws_bf16, 0, 16, 0)
    k1_meta = inspect_triton_compiled(k1_comp)
    print(f"  [Compile K1] {k1_meta}")
    k2_meta: dict[str, Any] = {}
    for bv in (128, 64, 32):
        k2_comp = launch_k2(be, v0, b0, out0, st0, ws_bf16, 0, 16, 0, init_zero=True, bv=bv)
        m = inspect_triton_compiled(k2_comp)
        k2_meta[f"bv{bv}"] = m
        print(f"  [Compile K2 BV={bv:3d}] {m}")
    be.synchronize()
    del q0, k0, v0, g0, b0, ws_bf16, out0, st0
    be.empty_cache()

    # Tier B + NaN poison + bit-exact + edge cases + zero-copy [1,T,H,D] check
    edges = []
    all_ok = True
    side = be.new_stream()
    for bsz, h, t_len in E0_EDGE_CASES:
        bh = bsz * h
        num_chunks = math.ceil(t_len / CHUNK)
        w_tiles = min(4, num_chunks)
        num_win = math.ceil(num_chunks / w_tiles)
        q, k, v, g, beta = make_inputs_inplace_bf16(bh, t_len, be.device)
        out_ref, s_ref = kda_token_ref(q, k, v, g, beta)

        out_sf = torch.full_like(q, float("nan"))
        s_sf = torch.full((bh, HEAD_DIM, HEAD_DIM), float("nan"), dtype=torch.float32, device=be.device)
        ws_full = Workspace.allocate(bh, num_chunks, be.device)
        run_sync_full(be, q, k, v, g, beta, out_sf, s_sf, ws_full)

        out_sr = torch.full_like(q, float("nan"))
        s_sr = torch.full((bh, HEAD_DIM, HEAD_DIM), float("nan"), dtype=torch.float32, device=be.device)
        ws_ring = Workspace.allocate(bh, 2 * w_tiles, be.device)
        run_sync_ring(be, q, k, v, g, beta, out_sr, s_sr, ws_ring, w_tiles)

        out_ar = torch.full_like(q, float("nan"))
        s_ar = torch.full((bh, HEAD_DIM, HEAD_DIM), float("nan"), dtype=torch.float32, device=be.device)
        events = [be.new_event(enable_timing=False) for _ in range(2 * num_win + 1)]
        run_async_ring(be, q, k, v, g, beta, out_ar, s_ar, ws_ring, w_tiles, side, events)
        be.synchronize()

        finite_ok = bool(
            torch.isfinite(out_sf).all()
            and torch.isfinite(s_sf).all()
            and torch.isfinite(out_sr).all()
            and torch.isfinite(s_sr).all()
            and torch.isfinite(out_ar).all()
            and torch.isfinite(s_ar).all()
        )
        d_sr = (out_sr - out_sf).abs().max().item()
        sd_sr = (s_sr - s_sf).abs().max().item()
        d_ar = (out_ar - out_sf).abs().max().item()
        sd_ar = (s_ar - s_sf).abs().max().item()
        err_max = (out_sf.float() - out_ref).abs().max().item()
        err_mean = (out_sf.float() - out_ref).abs().mean().item()
        s_max = (s_sf - s_ref).abs().max().item()

        # Also check zero-copy [1, T, H, D] layout for B=1
        zc_diff = 0.0
        if bsz == 1:
            q_b = q.transpose(0, 1).unsqueeze(0).contiguous()
            k_b = k.transpose(0, 1).unsqueeze(0).contiguous()
            v_b = v.transpose(0, 1).unsqueeze(0).contiguous()
            g_b = g.transpose(0, 1).unsqueeze(0).contiguous()
            b_b = beta.transpose(0, 1).unsqueeze(0).contiguous()
            o_b = torch.full_like(q_b, float("nan"))
            s_b = torch.full((bh, HEAD_DIM, HEAD_DIM), float("nan"), dtype=torch.float32, device=be.device)
            run_sync_full(be, q_b, k_b, v_b, g_b, b_b, o_b, s_b, ws_full)
            be.synchronize()
            zc_diff = (o_b.squeeze(0).transpose(0, 1) - out_sf).abs().max().item()

        ok = (
            finite_ok
            and d_sr == 0.0
            and sd_sr == 0.0
            and d_ar == 0.0
            and sd_ar == 0.0
            and zc_diff == 0.0
            and err_max <= TIER_B_BF16_OUT_MAX
            and err_mean <= TIER_B_BF16_OUT_MEAN
            and s_max <= TIER_B_BF16_S_MAX
        )
        all_ok = all_ok and ok
        edges.append(
            {
                "B": bsz,
                "H": h,
                "T": t_len,
                "err_max": err_max,
                "err_mean": err_mean,
                "s_max": s_max,
                "d_sr": d_sr,
                "d_ar": d_ar,
                "zero_copy_bthd_diff": zc_diff,
                "pass": ok,
            }
        )
        print(
            f"  [Edge] B={bsz} H={h} T={t_len:4d} | out_max={err_max:.3e} mean={err_mean:.3e} "
            f"S_max={s_max:.3e} | SR={d_sr:.1e} AR={d_ar:.1e} ZC={zc_diff:.1e} -> {'PASS' if ok else 'FAIL'}"
        )
        del q, k, v, g, beta, out_ref, s_ref, out_sf, s_sf, out_sr, s_sr, out_ar, s_ar, ws_full, ws_ring
        be.empty_cache()

    # Causality check
    q1, k1, v1, g1, b1 = make_inputs_inplace_bf16(4, 100, be.device)
    q2, k2, v2, g2, b2 = q1.clone(), k1.clone(), v1.clone(), g1.clone(), b1.clone()
    t0 = 37
    q2[:, t0 + 1 :, :] = -q2[:, t0 + 1 :, :]
    k2[:, t0 + 1 :, :] = -k2[:, t0 + 1 :, :]
    v2[:, t0 + 1 :, :] = -v2[:, t0 + 1 :, :]
    ws_c = Workspace.allocate(4, math.ceil(100 / CHUNK), be.device)
    o1, o2 = torch.full_like(q1, float("nan")), torch.full_like(q2, float("nan"))
    s1 = torch.full((4, HEAD_DIM, HEAD_DIM), float("nan"), dtype=torch.float32, device=be.device)
    s2 = torch.full_like(s1, float("nan"))
    run_sync_full(be, q1, k1, v1, g1, b1, o1, s1, ws_c)
    run_sync_full(be, q2, k2, v2, g2, b2, o2, s2, ws_c)
    be.synchronize()
    causal_diff = (o1[:, : t0 + 1, :] - o2[:, : t0 + 1, :]).abs().max().item()
    causal_ok = causal_diff == 0.0
    print(f"  [Causality] t0={t0} diff={causal_diff:.1e} -> {'PASS' if causal_ok else 'FAIL'}")

    overall = bool(tier_a["pass"] and all_ok and causal_ok)
    return {
        "tier_a_fp32": tier_a,
        "compile_audit": {"k1": k1_meta, "k2": k2_meta},
        "edge_cases": edges,
        "causality": {"t0": t0, "diff": causal_diff, "pass": causal_ok},
        "pass": overall,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", choices=["auto", "cuda", "npu"])
    ap.add_argument("--out", default="optimization/kda_l4/e0_report.json")
    args = ap.parse_args()

    be = DeviceBackend.create(args.device)
    rep = run_e0_suite(be)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        "VERIFY_JSON "
        + json.dumps(
            {
                "level": "LV2",
                "hw": "NVIDIA_L4",
                "step": "E0",
                "tier_a_pass": rep["tier_a_fp32"]["pass"],
                "causality_pass": rep["causality"]["pass"],
                "e0_pass": rep["pass"],
                "pass": rep["pass"],
            }
        )
    )
    return 0 if rep["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
