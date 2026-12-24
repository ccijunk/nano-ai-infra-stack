#!/usr/bin/env python3
"""V0 Ascend 910B4 / CUDA KDA K1/K2 kernel & E0 portability/parity gate.

Implements DESIGN v2 requirements:
  - Signed int64 pointer indexing (.to(tl.int64)) preventing overflow at BH=32, T > 512K
  - Full t < T tail masking with g=0.0, beta=0.0 zero-masking on out-of-bounds tokens
  - Configurable BV in K2 (grid = (bh, D // BV)) for 192 KB UB survival probing (E0-1)
  - In-place BF16 input construction (zero 7x FP32 memory spike)
  - Two-tier G1 precision gate (Tier A FP32 K1 integrity 1e-5 + Tier B BF16 5e-3)
  - NaN buffer poisoning, causality check, 0.0 bit-exact cross-mode parity, edge shapes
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
sys.path.insert(0, str(ROOT / "optimization" / "kda_910b4"))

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
from device_backend import DeviceBackend  # noqa: E402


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
    slot_base,
    CHUNK_SIZE: tl.constexpr,
    D: tl.constexpr,
):
    pid_c = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)

    c = chunk_start.to(tl.int64) + pid_c
    slot = slot_base.to(tl.int64) + pid_c
    t0 = c * CHUNK_SIZE

    offs_t = tl.arange(0, CHUNK_SIZE).to(tl.int64)
    offs_d = tl.arange(0, D).to(tl.int64)
    t_idx = t0 + offs_t
    mask_t = t_idx < T
    mask_2d = mask_t[:, None]

    in_base = pid_bh * stride_in_bh + t_idx[:, None] * stride_in_t + offs_d[None, :]
    q = tl.load(q_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
    k = tl.load(k_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
    # Zero-mask g and beta on OOB tail tokens so decay_last=exp(sum(g)) and rank-1 updates stay exact
    g = tl.load(g_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
    beta = tl.load(beta_ptr + pid_bh * stride_beta_bh + t_idx, mask=mask_t, other=0.0).to(tl.float32)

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

    # Exact (I + A)^(-1) in log2(16) = 4 steps since A is strictly lower-triangular (A^16 = 0)
    eye = (offs_t[:, None] == offs_t[None, :]).to(tl.float32)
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

    offs_t = tl.arange(0, CHUNK_SIZE).to(tl.int64)
    offs_dk = tl.arange(0, D).to(tl.int64)
    offs_dv = pid_v * BV + tl.arange(0, BV).to(tl.int64)

    state_base = pid_bh * stride_state_bh + offs_dk[:, None] * D + offs_dv[None, :]
    if init_zero:
        S = tl.zeros([D, BV], dtype=tl.float32)
    else:
        S = tl.load(state_ptr + state_base)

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

        v_off = pid_bh * stride_in_bh + t_idx[:, None] * stride_in_t + offs_dv[None, :]
        v = tl.load(v_ptr + v_off, mask=mask_2d, other=0.0).to(tl.float32)
        beta = tl.load(beta_ptr + pid_bh * stride_beta_bh + t_idx, mask=mask_t, other=0.0).to(
            tl.float32
        )

        ws_off = (
            pid_bh * stride_ws_bh + slot * stride_ws_slot + offs_t[:, None] * D + offs_dk[None, :]
        )
        q_d = tl.load(ws_qd_ptr + ws_off)
        w_down = tl.load(ws_wdown_ptr + ws_off)
        k_decay = tl.load(ws_kdecay_ptr + ws_off)

        mat_off = (
            pid_bh * stride_mat_bh
            + slot * stride_mat_slot
            + offs_t[:, None] * CHUNK_SIZE
            + offs_t[None, :]
        )
        inv = tl.load(ws_inv_ptr + mat_off)
        mqk = tl.load(ws_mqk_ptr + mat_off)

        vec_off = pid_bh * stride_vec_bh + slot * stride_vec_slot + offs_dk
        decay_last = tl.load(ws_glast_ptr + vec_off)

        v_scaled = (v * beta[:, None]).to(tl.bfloat16)
        u = tl.dot(inv, v_scaled)  # fp32 [16, BV]
        S_bf16 = S.to(tl.bfloat16)
        v_new = u - tl.dot(w_down, S_bf16)  # fp32 [16, BV]
        o = tl.dot(q_d, S_bf16) + tl.dot(mqk, v_new.to(tl.bfloat16))  # fp32 [16, BV]

        tl.store(out_ptr + v_off, o.to(tl.bfloat16), mask=mask_2d)
        S = S * decay_last[:, None] + tl.dot(tl.trans(k_decay), v_new.to(tl.bfloat16))

    tl.store(state_ptr + state_base, S)


@dataclass
class Workspace:
    qd: torch.Tensor
    wdown: torch.Tensor
    kdecay: torch.Tensor
    inv: torch.Tensor
    mqk: torch.Tensor
    glast: torch.Tensor

    @classmethod
    def allocate(cls, bh: int, num_slots: int, device: torch.device) -> "Workspace":
        return cls(
            qd=torch.empty((bh, num_slots, CHUNK, HEAD_DIM), dtype=torch.bfloat16, device=device),
            wdown=torch.empty((bh, num_slots, CHUNK, HEAD_DIM), dtype=torch.bfloat16, device=device),
            kdecay=torch.empty((bh, num_slots, CHUNK, HEAD_DIM), dtype=torch.bfloat16, device=device),
            inv=torch.empty((bh, num_slots, CHUNK, CHUNK), dtype=torch.bfloat16, device=device),
            mqk=torch.empty((bh, num_slots, CHUNK, CHUNK), dtype=torch.bfloat16, device=device),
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
    _k1_prepare_kernel[(num_chunks, bh)](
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


@torch.no_grad()
def kda_token_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 token-by-token KDA reference (3-step DPLR: decay -> rank-1 correct -> KV write)."""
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
    """Exact FP32 reference for K1 chunk intermediates (inv, w_down, decay_last)."""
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


def run_e0_suite(be: DeviceBackend, test_640k: bool = False) -> dict[str, Any]:
    print(f"\n=== E0 Portability, UB Compile & Two-Tier Parity Gate ({be.kind}: {be.device_name()}) ===")
    report: dict[str, Any] = {"ub_compile": [], "tier_a_k1": {}, "edge_cases": [], "causality": {}}

    # E0-1: UB Compilation Probe across BV & multibuffer
    q_p, k_p, v_p, g_p, b_p = make_inputs_inplace_bf16(4, 256, be.device)
    ws_p = Workspace.allocate(4, 16, be.device)
    out_p = torch.empty_like(q_p)
    st_p = torch.empty((4, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)

    configs = (
        [(128, None), (128, False), (128, True), (64, False), (64, True), (32, False)]
        if be.kind == "npu"
        else [(128, None), (64, None), (32, None)]
    )
    selected_bv = None
    selected_mb = None
    for bv, mb in configs:
        try:
            run_sync_full(be, q_p, k_p, v_p, g_p, b_p, out_p, st_p, ws_p, bv=bv, multibuffer=mb)
            be.synchronize()
            report["ub_compile"].append({"bv": bv, "multibuffer": mb, "status": "OK"})
            print(f"  [E0-1] Compile BV={bv:3d} multibuffer={str(mb):5s} -> OK")
            if selected_bv is None:
                selected_bv, selected_mb = bv, mb
        except Exception as exc:
            err_msg = str(exc).splitlines()[0][:240]
            report["ub_compile"].append({"bv": bv, "multibuffer": mb, "status": "FAIL", "error": err_msg})
            print(f"  [E0-1] Compile BV={bv:3d} multibuffer={str(mb):5s} -> FAIL ({err_msg})")

    if selected_bv is None:
        raise RuntimeError("E0-1 FAILED: No (BV, multibuffer) configuration compiled on target device!")
    report["selected_v0_config"] = {"bv": selected_bv, "multibuffer": selected_mb}
    print(f"  [E0-1] Selected V0 baseline config: BV={selected_bv}, multibuffer={selected_mb}")

    # E0-3 Tier A: K1 FP32 intermediate integrity (detects silent Cube ieee -> HF32/BF16 downgrade)
    inv_ref, wdown_ref, glast_ref = k1_fp32_ref(q_p, k_p, g_p, b_p)
    launch_k1(be, q_p, k_p, g_p, b_p, ws_p, 0, 16, 0, multibuffer=selected_mb)
    be.synchronize()
    # decay_last is stored in FP32 -> strict 1e-5; inv & w_down are stored in BF16 -> compare against ref.to(bf16)
    glast_max = (ws_p.glast - glast_ref).abs().max().item()
    inv_max_vs_bf16 = (ws_p.inv.float() - inv_ref.to(torch.bfloat16).float()).abs().max().item()
    wdown_max_vs_bf16 = (ws_p.wdown.float() - wdown_ref.to(torch.bfloat16).float()).abs().max().item()
    glast_ok = torch.allclose(ws_p.glast, glast_ref, rtol=TIER_A_FP32_RTOL, atol=TIER_A_FP32_ATOL)
    # Note: inv/wdown in BF16 can have 1-ULP (~8e-3 on O(1) values) vs FP32->BF16 rounding
    k1_bf16_ok = inv_max_vs_bf16 <= 2e-2 and wdown_max_vs_bf16 <= 2e-2
    report["tier_a_k1"] = {
        "glast_fp32_max_err": glast_max,
        "glast_allclose_1e5": glast_ok,
        "inv_vs_ref_bf16_max_err": inv_max_vs_bf16,
        "wdown_vs_ref_bf16_max_err": wdown_max_vs_bf16,
        "pass": bool(glast_ok and k1_bf16_ok),
    }
    print(
        f"  [E0-3 Tier A] K1 glast_fp32={glast_max:.3e} (1e-5={glast_ok}), "
        f"inv_vs_bf16={inv_max_vs_bf16:.3e}, wdown_vs_bf16={wdown_max_vs_bf16:.3e}"
    )

    del q_p, k_p, v_p, g_p, b_p, ws_p, out_p, st_p
    be.empty_cache()

    # E0-3 Tier B + E0-4 (Poisoning, Bit-Exact) + E0-5 (Edge Cases including T=1,15,17,1000)
    all_edges_ok = True
    side = be.new_stream()
    for bsz, h, t_len in E0_EDGE_CASES:
        bh = bsz * h
        num_chunks = math.ceil(t_len / CHUNK)
        w_tiles = min(4, num_chunks)
        num_win = math.ceil(num_chunks / w_tiles)

        q, k, v, g, beta = make_inputs_inplace_bf16(bh, t_len, be.device)
        out_ref, s_ref = kda_token_ref(q, k, v, g, beta)

        # Poison all output & state buffers with NaN before every run
        out_sf = torch.full_like(q, float("nan"))
        s_sf = torch.full((bh, HEAD_DIM, HEAD_DIM), float("nan"), dtype=torch.float32, device=be.device)
        ws_full = Workspace.allocate(bh, num_chunks, be.device)
        run_sync_full(be, q, k, v, g, beta, out_sf, s_sf, ws_full, bv=selected_bv, multibuffer=selected_mb)

        out_sr = torch.full_like(q, float("nan"))
        s_sr = torch.full((bh, HEAD_DIM, HEAD_DIM), float("nan"), dtype=torch.float32, device=be.device)
        ws_ring = Workspace.allocate(bh, 2 * w_tiles, be.device)
        run_sync_ring(
            be, q, k, v, g, beta, out_sr, s_sr, ws_ring, w_tiles, bv=selected_bv, multibuffer=selected_mb
        )

        out_ar = torch.full_like(q, float("nan"))
        s_ar = torch.full((bh, HEAD_DIM, HEAD_DIM), float("nan"), dtype=torch.float32, device=be.device)
        events = [be.new_event(enable_timing=False) for _ in range(2 * num_win + 1)]
        run_async_ring(
            be,
            q,
            k,
            v,
            g,
            beta,
            out_ar,
            s_ar,
            ws_ring,
            w_tiles,
            side,
            events,
            bv=selected_bv,
            multibuffer=selected_mb,
        )
        be.synchronize()

        finite_ok = bool(
            torch.isfinite(out_sf).all()
            and torch.isfinite(s_sf).all()
            and torch.isfinite(out_sr).all()
            and torch.isfinite(s_sr).all()
            and torch.isfinite(out_ar).all()
            and torch.isfinite(s_ar).all()
        )
        diff_sr = (out_sr - out_sf).abs().max().item()
        s_diff_sr = (s_sr - s_sf).abs().max().item()
        diff_ar = (out_ar - out_sf).abs().max().item()
        s_diff_ar = (s_ar - s_sf).abs().max().item()

        err_out_max = (out_sf.float() - out_ref).abs().max().item()
        err_out_mean = (out_sf.float() - out_ref).abs().mean().item()
        err_s_max = (s_sf - s_ref).abs().max().item()

        passed = (
            finite_ok
            and diff_sr == 0.0
            and s_diff_sr == 0.0
            and diff_ar == 0.0
            and s_diff_ar == 0.0
            and err_out_max <= TIER_B_BF16_OUT_MAX
            and err_out_mean <= TIER_B_BF16_OUT_MEAN
            and err_s_max <= TIER_B_BF16_S_MAX
        )
        all_edges_ok = all_edges_ok and passed
        row = {
            "B": bsz,
            "H": h,
            "T": t_len,
            "finite": finite_ok,
            "diff_sr": diff_sr,
            "s_diff_sr": s_diff_sr,
            "diff_ar": diff_ar,
            "s_diff_ar": s_diff_ar,
            "err_out_max": err_out_max,
            "err_out_mean": err_out_mean,
            "err_s_max": err_s_max,
            "pass": passed,
        }
        report["edge_cases"].append(row)
        print(
            f"  [E0-3/4/5] B={bsz} H={h} T={t_len:4d} | out_max={err_out_max:.3e} "
            f"out_mean={err_out_mean:.3e} S_max={err_s_max:.3e} | "
            f"SR={diff_sr:.1e}/{s_diff_sr:.1e} AR={diff_ar:.1e}/{s_diff_ar:.1e} -> {'PASS' if passed else 'FAIL'}"
        )
        del q, k, v, g, beta, out_ref, s_ref, out_sf, s_sf, out_sr, s_sr, out_ar, s_ar, ws_full, ws_ring
        be.empty_cache()

    # E0-4 Causality check (perturbing t > t0 leaves out[:, :t0+1] bitwise identical)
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
    run_sync_full(be, q1, k1, v1, g1, b1, o1, s1, ws_c, bv=selected_bv, multibuffer=selected_mb)
    run_sync_full(be, q2, k2, v2, g2, b2, o2, s2, ws_c, bv=selected_bv, multibuffer=selected_mb)
    be.synchronize()
    causal_diff = (o1[:, : t0 + 1, :] - o2[:, : t0 + 1, :]).abs().max().item()
    causal_ok = causal_diff == 0.0
    report["causality"] = {"t0": t0, "prefix_max_diff": causal_diff, "pass": causal_ok}
    print(f"  [E0-4 Causality] t0={t0}, prefix_max_diff={causal_diff:.1e} -> {'PASS' if causal_ok else 'FAIL'}")

    # Optional E0-2 640K int64 stress check
    if test_640k:
        bh_big, t_big, w_big = 32, 655360, 32
        q_b, k_b, v_b, g_b, b_b = make_inputs_inplace_bf16(bh_big, t_big, be.device)
        out_b = torch.empty_like(q_b)
        st_b = torch.empty((bh_big, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=be.device)
        ws_b = Workspace.allocate(bh_big, 2 * w_big, be.device)
        run_sync_ring(be, q_b, k_b, v_b, g_b, b_b, out_b, st_b, ws_b, w_big, bv=selected_bv, multibuffer=selected_mb)
        be.synchronize()
        int64_ok = bool(torch.isfinite(out_b[:, -16:, :]).all() and torch.isfinite(st_b).all())
        report["int64_640k"] = {"bh": bh_big, "t": t_big, "pass": int64_ok}
        print(f"  [E0-2 INT64 640K] BH={bh_big} T={t_big} finite -> {'PASS' if int64_ok else 'FAIL'}")
        all_edges_ok = all_edges_ok and int64_ok
        del q_b, k_b, v_b, g_b, b_b, out_b, st_b, ws_b
        be.empty_cache()

    overall_pass = bool(report["tier_a_k1"]["pass"] and all_edges_ok and causal_ok)
    report["pass"] = overall_pass
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "npu", "cuda"])
    ap.add_argument("--test-640k", action="store_true")
    ap.add_argument("--out", default="optimization/kda_910b4/e0_report.json")
    args = ap.parse_args()

    be = DeviceBackend.create(args.device)
    rep = run_e0_suite(be, test_640k=args.test_640k)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved E0 report to {out_path}")
    print(
        "VERIFY_JSON "
        + json.dumps(
            {
                "level": "LV2",
                "step": "E0",
                "device": be.kind,
                "selected_v0": rep["selected_v0_config"],
                "tier_a_pass": rep["tier_a_k1"]["pass"],
                "causality_pass": rep["causality"]["pass"],
                "pass": rep["pass"],
            }
        )
    )
    return 0 if rep["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
