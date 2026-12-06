#!/usr/bin/env python3
"""Controlled 3-mode KDA K1/K2 async window-pipelining experiment (Issue #39).

Compares three execution topologies sharing the exact same Triton K1/K2 kernels:
  1. sync-full  : Single stream, K1(all chunks) -> O(T) workspace -> K2(all chunks)
                  (mirrors MoonshotAI/FlashKDA & vLLM default execution)
  2. sync-ring  : Single stream, windowed K1(w) -> K2(w) over O(2W) 2-slot ring
                  (isolates L2 cache residency + VRAM savings from async overlap)
  3. async-ring : Dual CUDA streams (side=K1, main=K2) + double-buffered CUDA Events
                  over O(2W) 2-slot ring (mirrors lukealonso/b12x in FlashInfer 1.4.0)

Experiments:
  - Check 0 : Numerical parity against fp32 token-by-token reference & cross-mode exactness
  - E1      : SM overlap crossover across B*H vs. GPU SM count
  - E1b     : torch.profiler Chrome-trace proof of concurrent K1/K2 GPU execution
  - E2      : L2 cache residency sweep across window footprints straddling L2 size
  - E3      : Long-context workspace VRAM scaling & OOM boundary
  - E4      : Optional head-to-head comparison against flash-linear-attention (fla)

Presets:
  --preset auto|sm86|a100   Hardware-adaptive sweep ranges (auto selects a100 on >=64 SMs & >=24 GiB)
  --compare-fla             Run E4 comparison against fla.ops.kda.chunk_kda if installed
  --out results.json        Save structured benchmark results to JSON
  --quick                   Reduced iterations & shorter sweeps for fast smoke testing
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

CHUNK = 16
HEAD_DIM = 128
# Workspace record size per (chunk, head):
#   q_d (16*128 bf16 = 4096 B) + w_down (4096 B) + k_decay (4096 B)
#   + inv (16*16 bf16 = 512 B) + mqk (512 B) + decay_last (128 fp32 = 512 B)
RECORD_BYTES = 4096 * 3 + 512 * 3  # 13,824 B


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
    chunk_start,
    slot_base,
    CHUNK_SIZE: tl.constexpr,
    D: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_bh = tl.program_id(1)

    c = chunk_start + pid_c
    slot = slot_base + pid_c
    t0 = c * CHUNK_SIZE

    offs_t = tl.arange(0, CHUNK_SIZE)
    offs_d = tl.arange(0, D)

    in_base = pid_bh * stride_in_bh + (t0 + offs_t[:, None]) * stride_in_t + offs_d[None, :]
    q = tl.load(q_ptr + in_base).to(tl.float32)
    k = tl.load(k_ptr + in_base).to(tl.float32)
    g = tl.load(g_ptr + in_base).to(tl.float32)
    beta = tl.load(beta_ptr + pid_bh * stride_beta_bh + (t0 + offs_t)).to(tl.float32)

    # Bounded log-decay cumsum within chunk [16, 128]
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
    chunk_start,
    num_chunks_in_launch,
    slot_base,
    init_zero: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    D: tl.constexpr,
):
    pid_bh = tl.program_id(0)

    offs_t = tl.arange(0, CHUNK_SIZE)
    offs_d = tl.arange(0, D)

    state_base = pid_bh * stride_state_bh + offs_d[:, None] * D + offs_d[None, :]
    if init_zero:
        S = tl.zeros([D, D], dtype=tl.float32)
    else:
        S = tl.load(state_ptr + state_base)

    for i in range(num_chunks_in_launch):
        c = chunk_start + i
        slot = slot_base + i
        t0 = c * CHUNK_SIZE

        in_off = pid_bh * stride_in_bh + (t0 + offs_t[:, None]) * stride_in_t + offs_d[None, :]
        v = tl.load(v_ptr + in_off).to(tl.float32)
        beta = tl.load(beta_ptr + pid_bh * stride_beta_bh + (t0 + offs_t)).to(tl.float32)

        ws_off = (
            pid_bh * stride_ws_bh + slot * stride_ws_slot + offs_t[:, None] * D + offs_d[None, :]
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

        vec_off = pid_bh * stride_vec_bh + slot * stride_vec_slot + offs_d
        decay_last = tl.load(ws_glast_ptr + vec_off)

        v_scaled = (v * beta[:, None]).to(tl.bfloat16)
        u = tl.dot(inv, v_scaled)  # fp32 [16, 128]
        S_bf16 = S.to(tl.bfloat16)
        v_new = u - tl.dot(w_down, S_bf16)  # fp32 [16, 128]
        o = tl.dot(q_d, S_bf16) + tl.dot(mqk, v_new.to(tl.bfloat16))  # fp32 [16, 128]

        tl.store(out_ptr + in_off, o.to(tl.bfloat16))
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


def _launch_k1(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ws: Workspace,
    chunk_start: int,
    num_chunks: int,
    slot_base: int,
) -> None:
    bh = q.shape[0]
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
        chunk_start,
        slot_base,
        CHUNK_SIZE=CHUNK,
        D=HEAD_DIM,
        num_warps=4,
    )


def _launch_k2(
    v: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
    state: torch.Tensor,
    ws: Workspace,
    chunk_start: int,
    num_chunks: int,
    slot_base: int,
    init_zero: bool,
) -> None:
    bh = v.shape[0]
    _k2_recurrence_kernel[(bh,)](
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
        chunk_start,
        num_chunks,
        slot_base,
        init_zero=init_zero,
        CHUNK_SIZE=CHUNK,
        D=HEAD_DIM,
        num_warps=8,
        num_stages=2,
    )


def run_sync_full(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
    state: torch.Tensor,
    ws: Workspace,
) -> None:
    num_chunks = q.shape[1] // CHUNK
    _launch_k1(q, k, g, beta, ws, 0, num_chunks, 0)
    _launch_k2(v, beta, out, state, ws, 0, num_chunks, 0, init_zero=True)


def run_sync_ring(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
    state: torch.Tensor,
    ws: Workspace,
    window_tiles: int,
) -> None:
    num_chunks = q.shape[1] // CHUNK
    num_windows = (num_chunks + window_tiles - 1) // window_tiles
    for w in range(num_windows):
        chunk_start = w * window_tiles
        cur_chunks = min(window_tiles, num_chunks - chunk_start)
        slot_base = (w & 1) * window_tiles
        _launch_k1(q, k, g, beta, ws, chunk_start, cur_chunks, slot_base)
        _launch_k2(v, beta, out, state, ws, chunk_start, cur_chunks, slot_base, init_zero=(w == 0))


def run_async_ring(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
    state: torch.Tensor,
    ws: Workspace,
    window_tiles: int,
    side_stream: torch.cuda.Stream,
    events: list[torch.cuda.Event],
) -> None:
    num_chunks = q.shape[1] // CHUNK
    num_windows = (num_chunks + window_tiles - 1) // window_tiles
    main = torch.cuda.current_stream(q.device)
    fork = events[2 * num_windows]
    fork.record(main)
    side_stream.wait_event(fork)
    for w in range(num_windows):
        chunk_start = w * window_tiles
        cur_chunks = min(window_tiles, num_chunks - chunk_start)
        slot_base = (w & 1) * window_tiles
        with torch.cuda.stream(side_stream):
            if w >= 2:
                side_stream.wait_event(events[num_windows + w - 2])
            _launch_k1(q, k, g, beta, ws, chunk_start, cur_chunks, slot_base)
            events[w].record(side_stream)
        main.wait_event(events[w])
        _launch_k2(v, beta, out, state, ws, chunk_start, cur_chunks, slot_base, init_zero=(w == 0))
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
    """Exact fp32 token-by-token KDA reference in key-first S [D_k, D_v] layout."""
    bh, t_len, d = q.shape
    qf, kf, vf, gf, bf = (
        q.float(),
        k.float(),
        v.float(),
        g.float(),
        beta.float(),
    )
    S = torch.zeros((bh, d, d), dtype=torch.float32, device=q.device)
    out = torch.empty((bh, t_len, d), dtype=torch.float32, device=q.device)
    for t in range(t_len):
        alpha = gf[:, t, :].exp()  # [bh, d]
        S = S * alpha[:, :, None]
        k_t = kf[:, t, :]
        # k_t @ S -> [bh, d]
        v_old = torch.bmm(k_t.unsqueeze(1), S).squeeze(1)
        delta = vf[:, t, :] - v_old
        S = S + bf[:, t, None, None] * torch.bmm(k_t.unsqueeze(2), delta.unsqueeze(1))
        out[:, t, :] = torch.bmm(qf[:, t, :].unsqueeze(1), S).squeeze(1)
    return out, S


def make_inputs(
    bh: int, t_len: int, device: torch.device, seed: int = 42
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn((bh, t_len, HEAD_DIM), device=device, dtype=torch.float32, generator=gen)
    k = torch.randn((bh, t_len, HEAD_DIM), device=device, dtype=torch.float32, generator=gen)
    q = torch.nn.functional.normalize(q, dim=-1).to(torch.bfloat16)
    k = torch.nn.functional.normalize(k, dim=-1).to(torch.bfloat16)
    v = (0.5 * torch.randn((bh, t_len, HEAD_DIM), device=device, dtype=torch.float32, generator=gen)).to(
        torch.bfloat16
    )
    g = (-0.18 * torch.rand((bh, t_len, HEAD_DIM), device=device, dtype=torch.float32, generator=gen) - 0.01).to(
        torch.bfloat16
    )
    beta = (0.4 * torch.rand((bh, t_len), device=device, dtype=torch.float32, generator=gen) + 0.05).to(
        torch.bfloat16
    )
    return q, k, v, g, beta


def bench_ms(fn, warmup: int = 5, iters: int = 15) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


PRESETS: dict[str, dict] = {
    "sm86": {
        "e1_t": 8192,
        "e1_w": 16,
        "e1_bh": [1, 2, 4, 8, 12, 16, 20, 32, 48],
        "e1b_t": 8192,
        "e1b_w": 16,
        "e1b_bh": [4, 32],
        "e2_bh": 8,
        "e2_t": 16384,
        "e2_w": [2, 4, 8, 16, 32, 64, 128, 256],
        "e3_bh": 16,
        "e3_w": 16,
        "e3_t": [2048, 8192, 32768, 65536, 98304, 131072],
        "e4_w": 64,
        "e4_pairs": [(8, 2048), (8, 8192), (8, 32768)],
    },
    "l4": {
        "e1_t": 8192,
        "e1_w": 32,
        "e1_bh": [4, 8, 12, 16, 24, 32, 48, 58, 84, 116],
        "e1b_t": 8192,
        "e1b_w": 32,
        "e1b_bh": [8, 96],
        "e2_bh": 16,
        "e2_t": 32768,
        "e2_w": [8, 16, 32, 64, 128, 256, 512],
        "e3_bh": 32,
        "e3_w": 64,
        "e3_t": [8192, 32768, 131072, 262144, 393216],
        "e4_w": 64,
        "e4_pairs": [
            (16, 4096),
            (16, 16384),
            (16, 65536),
            (16, 131072),
            (32, 4096),
            (32, 16384),
            (32, 65536),
            (32, 131072),
        ],
    },
    "a100": {
        "e1_t": 8192,
        "e1_w": 32,
        "e1_bh": [4, 8, 16, 32, 48, 64, 96, 108, 144, 216],
        "e1b_t": 8192,
        "e1b_w": 32,
        "e1b_bh": [16, 160],
        "e2_bh": 16,
        "e2_t": 32768,
        "e2_w": [8, 16, 32, 64, 128, 256, 512],
        "e3_bh": 32,
        "e3_w": 64,
        "e3_t": [8192, 32768, 131072, 262144, 524288],
        "e4_w": 64,
        "e4_pairs": [
            (16, 4096),
            (16, 16384),
            (16, 65536),
            (16, 131072),
            (32, 4096),
            (32, 16384),
            (32, 65536),
            (32, 131072),
        ],
    },
}


def resolve_preset(name: str, props, quick: bool = False) -> tuple[str, dict]:
    if name == "auto":
        vram_gib = props.total_memory / (1024**3)
        if props.multi_processor_count >= 64 and vram_gib >= 24.0:
            name = "a100"
        elif props.multi_processor_count >= 40 and vram_gib >= 16.0:
            name = "l4"
        else:
            name = "sm86"
    cfg = {k: (list(v) if isinstance(v, list) else v) for k, v in PRESETS[name].items()}
    if quick:
        cfg["e1_bh"] = cfg["e1_bh"][:4]
        cfg["e2_w"] = cfg["e2_w"][::2]
        cfg["e3_t"] = cfg["e3_t"][:3]
        cfg["e4_pairs"] = cfg["e4_pairs"][:2]
    return name, cfg


def check_0_numerical_parity(device: torch.device) -> dict:
    print("\n=== Check 0: Numerical Parity (B=2, H=4 -> BH=8, T=256, W=4) ===")
    bh, t_len, w_tiles = 8, 256, 4
    q, k, v, g, beta = make_inputs(bh, t_len, device)

    out_ref, s_ref = kda_token_ref(q, k, v, g, beta)

    num_chunks = t_len // CHUNK
    num_windows = (num_chunks + w_tiles - 1) // w_tiles

    ws_full = Workspace.allocate(bh, num_chunks, device)
    out_full = torch.empty_like(q)
    s_full = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=device)
    run_sync_full(q, k, v, g, beta, out_full, s_full, ws_full)

    ws_ring = Workspace.allocate(bh, 2 * w_tiles, device)
    out_sring = torch.empty_like(q)
    s_sring = torch.empty_like(s_full)
    run_sync_ring(q, k, v, g, beta, out_sring, s_sring, ws_ring, w_tiles)

    side = torch.cuda.Stream(device=device)
    events = [torch.cuda.Event() for _ in range(2 * num_windows + 1)]
    out_aring = torch.empty_like(q)
    s_aring = torch.empty_like(s_full)
    run_async_ring(q, k, v, g, beta, out_aring, s_aring, ws_ring, w_tiles, side, events)
    torch.cuda.synchronize()

    diff_sr = (out_full.float() - out_sring.float()).abs().max().item()
    diff_ar = (out_full.float() - out_aring.float()).abs().max().item()
    s_diff_ar = (s_full - s_aring).abs().max().item()
    err_ref_max = (out_full.float() - out_ref).abs().max().item()
    err_ref_mean = (out_full.float() - out_ref).abs().mean().item()
    s_err_ref = (s_full - s_ref).abs().max().item()

    print(f"  max|sync-full - sync-ring|  (out)  = {diff_sr:.3e}")
    print(f"  max|sync-full - async-ring| (out)  = {diff_ar:.3e}")
    print(f"  max|sync-full - async-ring| (S)    = {s_diff_ar:.3e}")
    print(f"  max|sync-full - fp32_ref|   (out)  = {err_ref_max:.3e} (mean={err_ref_mean:.3e})")
    print(f"  max|sync-full - fp32_ref|   (S)    = {s_err_ref:.3e}")

    assert diff_sr == 0.0, f"sync-ring diverged from sync-full: {diff_sr}"
    assert diff_ar == 0.0, f"async-ring diverged from sync-full: {diff_ar}"
    assert s_diff_ar == 0.0, f"async-ring state diverged: {s_diff_ar}"
    assert err_ref_max < 5e-2, f"output error vs fp32 ref too high: {err_ref_max}"
    assert err_ref_mean < 5e-3, f"mean output error too high: {err_ref_mean}"
    print("  [PASS] All numerical parity assertions passed.")
    return {
        "diff_sync_ring": diff_sr,
        "diff_async_ring": diff_ar,
        "s_diff_async_ring": s_diff_ar,
        "max_err_vs_fp32_ref": err_ref_max,
        "mean_err_vs_fp32_ref": err_ref_mean,
        "s_err_vs_fp32_ref": s_err_ref,
    }


def run_e1_sm_overlap(
    device: torch.device, num_sms: int, cfg: dict, warmup: int, iters: int
) -> list[dict]:
    t_len = cfg["e1_t"]
    w_tiles = cfg["e1_w"]
    bh_list = cfg["e1_bh"]
    print(f"\n=== E1: SM Overlap Crossover (T={t_len}, D={HEAD_DIM}, W={w_tiles}, num_SMs={num_sms}) ===")
    num_chunks = t_len // CHUNK
    num_windows = (num_chunks + w_tiles - 1) // w_tiles

    side = torch.cuda.Stream(device=device)
    events = [torch.cuda.Event() for _ in range(2 * num_windows + 1)]
    rows = []

    # Prime GPU clocks / kernels once so BH=1 standalone K2 is not skewed by cold start
    q0, k0, v0, g0, b0 = make_inputs(bh_list[0], t_len, device)
    o0 = torch.empty_like(q0)
    s0 = torch.empty((bh_list[0], HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=device)
    ws0 = Workspace.allocate(bh_list[0], num_chunks, device)
    for _ in range(2):
        _launch_k1(q0, k0, g0, b0, ws0, 0, num_chunks, 0)
        _launch_k2(v0, b0, o0, s0, ws0, 0, num_chunks, 0, True)
    torch.cuda.synchronize()
    del q0, k0, v0, g0, b0, o0, s0, ws0
    torch.cuda.empty_cache()

    header = (
        f"{'BH':>4} {'BH/SM':>6} {'K1(ms)':>8} {'K2(ms)':>8} {'SyncFull':>9} "
        f"{'SyncRing':>9} {'AsyncRing':>10} {'L2Win%':>8} {'AsyncGain%':>11} {'TotalGain%':>11}"
    )
    print(header)
    print("-" * len(header))

    for bh in bh_list:
        q, k, v, g, beta = make_inputs(bh, t_len, device)
        out = torch.empty_like(q)
        state = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=device)
        ws_full = Workspace.allocate(bh, num_chunks, device)
        ws_ring = Workspace.allocate(bh, 2 * w_tiles, device)

        t_k1 = bench_ms(lambda: _launch_k1(q, k, g, beta, ws_full, 0, num_chunks, 0), warmup, iters)
        t_k2 = bench_ms(
            lambda: _launch_k2(v, beta, out, state, ws_full, 0, num_chunks, 0, True), warmup, iters
        )
        t_sf = bench_ms(lambda: run_sync_full(q, k, v, g, beta, out, state, ws_full), warmup, iters)
        t_sr = bench_ms(
            lambda: run_sync_ring(q, k, v, g, beta, out, state, ws_ring, w_tiles), warmup, iters
        )
        t_ar = bench_ms(
            lambda: run_async_ring(q, k, v, g, beta, out, state, ws_ring, w_tiles, side, events),
            warmup,
            iters,
        )

        l2_pct = (t_sf - t_sr) / t_sf * 100.0
        async_pct = (t_sr - t_ar) / t_sr * 100.0
        total_pct = (t_sf - t_ar) / t_sf * 100.0
        print(
            f"{bh:4d} {bh / num_sms:6.2f} {t_k1:8.3f} {t_k2:8.3f} {t_sf:9.3f} "
            f"{t_sr:9.3f} {t_ar:10.3f} {l2_pct:+7.2f}% {async_pct:+10.2f}% {total_pct:+10.2f}%"
        )
        rows.append(
            {
                "bh": bh,
                "bh_per_sm": bh / num_sms,
                "k1_ms": t_k1,
                "k2_ms": t_k2,
                "sync_full_ms": t_sf,
                "sync_ring_ms": t_sr,
                "async_ring_ms": t_ar,
                "l2_win_pct": l2_pct,
                "async_gain_pct": async_pct,
                "total_gain_pct": total_pct,
            }
        )
        del q, k, v, g, beta, out, state, ws_full, ws_ring
        torch.cuda.empty_cache()
    return rows


def _merged_interval_total_and_overlap(
    iv_a: list[tuple[float, float]], iv_b: list[tuple[float, float]]
) -> tuple[float, float, float]:
    def merge(ivs: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if not ivs:
            return []
        ivs = sorted(ivs)
        res = [ivs[0]]
        for s, e in ivs[1:]:
            if s <= res[-1][1]:
                res[-1] = (res[-1][0], max(res[-1][1], e))
            else:
                res.append((s, e))
        return res

    ma = merge(iv_a)
    mb = merge(iv_b)
    tot_a = sum(e - s for s, e in ma)
    tot_b = sum(e - s for s, e in mb)
    overlap = 0.0
    i = j = 0
    while i < len(ma) and j < len(mb):
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if hi > lo:
            overlap += hi - lo
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return tot_a, tot_b, overlap


def run_e1b_profiler_overlap(device: torch.device, num_sms: int, cfg: dict) -> list[dict]:
    t_len = cfg["e1b_t"]
    w_tiles = cfg["e1b_w"]
    bh_list = cfg["e1b_bh"]
    print(f"\n=== E1b: torch.profiler Kernel Concurrency Proof (T={t_len}, W={w_tiles}) ===")
    num_windows = ((t_len // CHUNK) + w_tiles - 1) // w_tiles
    side = torch.cuda.Stream(device=device)
    events = [torch.cuda.Event() for _ in range(2 * num_windows + 1)]
    rows = []

    for bh in bh_list:
        q, k, v, g, beta = make_inputs(bh, t_len, device)
        out = torch.empty_like(q)
        state = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=device)
        ws_ring = Workspace.allocate(bh, 2 * w_tiles, device)

        for _ in range(3):
            run_async_ring(q, k, v, g, beta, out, state, ws_ring, w_tiles, side, events)
        torch.cuda.synchronize()

        trace_path = f"/tmp/kda_trace_bh{bh}.json"
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            run_async_ring(q, k, v, g, beta, out, state, ws_ring, w_tiles, side, events)
            torch.cuda.synchronize()
        prof.export_chrome_trace(trace_path)

        with open(trace_path) as f:
            trace = json.load(f)

        k1_ivs: list[tuple[float, float]] = []
        k2_ivs: list[tuple[float, float]] = []
        for ev in trace.get("traceEvents", []):
            if ev.get("cat") == "kernel":
                name = ev.get("name", "")
                ts = float(ev.get("ts", 0.0))
                dur = float(ev.get("dur", 0.0))
                if "_k1_prepare_kernel" in name:
                    k1_ivs.append((ts, ts + dur))
                elif "_k2_recurrence_kernel" in name:
                    k2_ivs.append((ts, ts + dur))

        k1_us, k2_us, ov_us = _merged_interval_total_and_overlap(k1_ivs, k2_ivs)
        ov_pct = (ov_us / k1_us * 100.0) if k1_us > 0 else 0.0
        print(
            f"  BH={bh:3d} ({bh / num_sms:.2f}x SMs): K1_sum={k1_us:8.1f} us, "
            f"K2_sum={k2_us:8.1f} us, Concurrent_Overlap={ov_us:8.1f} us "
            f"({ov_pct:5.1f}% of K1 overlapped with K2) -> {trace_path}"
        )
        rows.append(
            {
                "bh": bh,
                "bh_per_sm": bh / num_sms,
                "k1_us": k1_us,
                "k2_us": k2_us,
                "overlap_us": ov_us,
                "overlap_pct_of_k1": ov_pct,
                "trace_path": trace_path,
            }
        )
        del q, k, v, g, beta, out, state, ws_ring
        torch.cuda.empty_cache()
    return rows


def run_e2_l2_residency(
    device: torch.device, l2_bytes: int, cfg: dict, warmup: int, iters: int
) -> list[dict]:
    bh = cfg["e2_bh"]
    t_len = cfg["e2_t"]
    w_list = cfg["e2_w"]
    l2_mb = l2_bytes / (1024 * 1024)
    print(f"\n=== E2: L2 Cache Residency Sweep (BH={bh}, T={t_len}, L2={l2_mb:.2f} MB) ===")
    num_chunks = t_len // CHUNK

    q, k, v, g, beta = make_inputs(bh, t_len, device)
    out = torch.empty_like(q)
    state = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=device)
    ws_full = Workspace.allocate(bh, num_chunks, device)
    t_sf = bench_ms(lambda: run_sync_full(q, k, v, g, beta, out, state, ws_full), warmup, iters)
    full_ws_mb = bh * num_chunks * RECORD_BYTES / (1024 * 1024)
    print(f"  Baseline sync-full: {t_sf:.3f} ms (full workspace = {full_ws_mb:.2f} MB)")
    del ws_full
    torch.cuda.empty_cache()

    header = (
        f"{'W':>4} {'RingMB':>8} {'Ring/L2':>8} {'SyncFull':>9} "
        f"{'SyncRing':>9} {'AsyncRing':>10} {'L2Win%':>8} {'AsyncGain%':>11} {'TotalGain%':>11}"
    )
    print(header)
    print("-" * len(header))

    side = torch.cuda.Stream(device=device)
    rows = []
    for w_tiles in w_list:
        num_windows = (num_chunks + w_tiles - 1) // w_tiles
        events = [torch.cuda.Event() for _ in range(2 * num_windows + 1)]
        ws_ring = Workspace.allocate(bh, 2 * w_tiles, device)
        ring_bytes = bh * (2 * w_tiles) * RECORD_BYTES
        ring_mb = ring_bytes / (1024 * 1024)

        t_sr = bench_ms(
            lambda: run_sync_ring(q, k, v, g, beta, out, state, ws_ring, w_tiles), warmup, iters
        )
        t_ar = bench_ms(
            lambda: run_async_ring(q, k, v, g, beta, out, state, ws_ring, w_tiles, side, events),
            warmup,
            iters,
        )
        l2_pct = (t_sf - t_sr) / t_sf * 100.0
        async_pct = (t_sr - t_ar) / t_sr * 100.0
        total_pct = (t_sf - t_ar) / t_sf * 100.0
        print(
            f"{w_tiles:4d} {ring_mb:8.2f} {ring_bytes / l2_bytes:7.2f}x {t_sf:9.3f} "
            f"{t_sr:9.3f} {t_ar:10.3f} {l2_pct:+7.2f}% {async_pct:+10.2f}% {total_pct:+10.2f}%"
        )
        rows.append(
            {
                "w": w_tiles,
                "ring_mb": ring_mb,
                "ring_to_l2": ring_bytes / l2_bytes,
                "sync_full_ms": t_sf,
                "sync_ring_ms": t_sr,
                "async_ring_ms": t_ar,
                "l2_win_pct": l2_pct,
                "async_gain_pct": async_pct,
                "total_gain_pct": total_pct,
            }
        )
        del ws_ring
        torch.cuda.empty_cache()

    del q, k, v, g, beta, out, state
    torch.cuda.empty_cache()
    return rows


def run_e3_vram_scaling(device: torch.device, cfg: dict) -> list[dict]:
    bh = cfg["e3_bh"]
    w_tiles = cfg["e3_w"]
    t_list = cfg["e3_t"]
    print(f"\n=== E3: Long-Context Workspace VRAM Scaling & OOM Boundary (BH={bh}, W={w_tiles}) ===")

    header = (
        f"{'T':>7} {'SyncFull_WS(MB)':>16} {'SyncFull_Peak(MB)':>18} "
        f"{'AsyncRing_WS(MB)':>17} {'AsyncRing_Peak(MB)':>19} {'Status':>18}"
    )
    print(header)
    print("-" * len(header))

    side = torch.cuda.Stream(device=device)
    rows = []

    for t_len in t_list:
        num_chunks = t_len // CHUNK
        num_windows = (num_chunks + w_tiles - 1) // w_tiles
        sf_ws_mb = bh * num_chunks * RECORD_BYTES / (1024 * 1024)
        ar_ws_mb = bh * 2 * w_tiles * RECORD_BYTES / (1024 * 1024)

        def measure_mode(mode: str) -> tuple[float | None, str]:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            try:
                q, k, v, g, beta = make_inputs(bh, t_len, device)
                out = torch.empty_like(q)
                state = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=device)
                if mode == "sync-full":
                    ws = Workspace.allocate(bh, num_chunks, device)
                    run_sync_full(q, k, v, g, beta, out, state, ws)
                else:
                    ws = Workspace.allocate(bh, 2 * w_tiles, device)
                    events = [torch.cuda.Event() for _ in range(2 * num_windows + 1)]
                    run_async_ring(q, k, v, g, beta, out, state, ws, w_tiles, side, events)
                torch.cuda.synchronize()
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                return peak_mb, "OK"
            except torch.OutOfMemoryError:
                return None, "OOM"

        sf_peak, sf_st = measure_mode("sync-full")
        ar_peak, ar_st = measure_mode("async-ring")
        sf_str = f"{sf_peak:18.1f}" if sf_peak is not None else f"{'OOM':>18}"
        ar_str = f"{ar_peak:19.1f}" if ar_peak is not None else f"{'OOM':>19}"
        status = f"SF:{sf_st} / AR:{ar_st}"
        print(f"{t_len:7d} {sf_ws_mb:16.2f} {sf_str} {ar_ws_mb:17.2f} {ar_str} {status:>18}")
        rows.append(
            {
                "t": t_len,
                "sync_full_ws_mb": sf_ws_mb,
                "sync_full_peak_mb": sf_peak,
                "sync_full_status": sf_st,
                "async_ring_ws_mb": ar_ws_mb,
                "async_ring_peak_mb": ar_peak,
                "async_ring_status": ar_st,
            }
        )
        gc.collect()
        torch.cuda.empty_cache()
    return rows


def run_e4_compare_fla(
    device: torch.device, cfg: dict, warmup: int, iters: int
) -> dict:
    print("\n=== E4: Industry Baseline Comparison vs. fla.ops.kda.chunk_kda ===")
    try:
        from fla.ops.kda import chunk_kda
    except ImportError as exc:
        msg = f"fla not installed ({exc}); skip E4. On Colab run: pip install flash-linear-attention"
        print(f"  [SKIP] {msg}")
        return {"skipped": True, "reason": msg, "rows": []}

    # 1. Parity check against fla chunk_kda (B=1, H=4, T=256)
    bh_chk, t_chk, w_chk = 4, 256, 4
    q, k, v, g, beta = make_inputs(bh_chk, t_chk, device)
    ws_ring = Workspace.allocate(bh_chk, 2 * w_chk, device)
    out_ar = torch.empty_like(q)
    s_ar = torch.empty((bh_chk, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=device)
    side = torch.cuda.Stream(device=device)
    num_win_chk = (t_chk // CHUNK + w_chk - 1) // w_chk
    events_chk = [torch.cuda.Event() for _ in range(2 * num_win_chk + 1)]
    run_async_ring(q, k, v, g, beta, out_ar, s_ar, ws_ring, w_chk, side, events_chk)

    # fla layout: q,k,v,g [B, T, H, D], beta [B, T, H]
    qf = q.transpose(0, 1).unsqueeze(0).contiguous()
    kf = k.transpose(0, 1).unsqueeze(0).contiguous()
    vf = v.transpose(0, 1).unsqueeze(0).contiguous()
    gf = g.transpose(0, 1).unsqueeze(0).contiguous()
    bf = beta.transpose(0, 1).unsqueeze(0).contiguous()
    out_fla, _ = chunk_kda(
        qf, kf, vf, gf, bf, scale=1.0, output_final_state=True, use_qk_l2norm_in_kernel=False
    )
    torch.cuda.synchronize()
    out_fla_bh = out_fla.squeeze(0).transpose(0, 1)
    fla_max_diff = (out_ar.float() - out_fla_bh.float()).abs().max().item()
    fla_mean_diff = (out_ar.float() - out_fla_bh.float()).abs().mean().item()
    print(f"  Parity (B=1, H=4, T=256): max|async-ring - fla|={fla_max_diff:.3e} (mean={fla_mean_diff:.3e})")
    del q, k, v, g, beta, ws_ring, out_ar, s_ar, qf, kf, vf, gf, bf, out_fla, out_fla_bh
    torch.cuda.empty_cache()

    w_tiles = cfg["e4_w"]
    pairs = cfg["e4_pairs"]
    header = (
        f"{'H':>4} {'T':>7} {'fla(ms)':>10} {'SyncFull(ms)':>13} {'AsyncRing(ms)':>14} "
        f"{'vs_fla(AR)':>11} {'fla_Peak(MB)':>13} {'SF_Peak(MB)':>12} {'AR_Peak(MB)':>12}"
    )
    print(header)
    print("-" * len(header))

    rows = []
    for bh, t_len in pairs:
        num_chunks = t_len // CHUNK
        num_windows = (num_chunks + w_tiles - 1) // w_tiles

        def bench_fla() -> tuple[float | None, float | None]:
            gc.collect()
            torch.cuda.empty_cache()
            try:
                q_, k_, v_, g_, b_ = make_inputs(bh, t_len, device)
                qf_ = q_.transpose(0, 1).unsqueeze(0).contiguous()
                kf_ = k_.transpose(0, 1).unsqueeze(0).contiguous()
                vf_ = v_.transpose(0, 1).unsqueeze(0).contiguous()
                gf_ = g_.transpose(0, 1).unsqueeze(0).contiguous()
                bf_ = b_.transpose(0, 1).unsqueeze(0).contiguous()
                del q_, k_, v_, g_, b_
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                ms = bench_ms(
                    lambda: chunk_kda(
                        qf_,
                        kf_,
                        vf_,
                        gf_,
                        bf_,
                        scale=1.0,
                        output_final_state=True,
                        use_qk_l2norm_in_kernel=False,
                    ),
                    warmup,
                    iters,
                )
                peak = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                return ms, peak
            except torch.OutOfMemoryError:
                return None, None

        def bench_ours(mode: str) -> tuple[float | None, float | None]:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            try:
                q_, k_, v_, g_, b_ = make_inputs(bh, t_len, device)
                out_ = torch.empty_like(q_)
                state_ = torch.empty((bh, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=device)
                if mode == "sync-full":
                    ws_ = Workspace.allocate(bh, num_chunks, device)
                    ms = bench_ms(
                        lambda: run_sync_full(q_, k_, v_, g_, b_, out_, state_, ws_), warmup, iters
                    )
                else:
                    ws_ = Workspace.allocate(bh, 2 * w_tiles, device)
                    events_ = [torch.cuda.Event() for _ in range(2 * num_windows + 1)]
                    ms = bench_ms(
                        lambda: run_async_ring(
                            q_, k_, v_, g_, b_, out_, state_, ws_, w_tiles, side, events_
                        ),
                        warmup,
                        iters,
                    )
                peak = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                return ms, peak
            except torch.OutOfMemoryError:
                return None, None

        fla_ms, fla_peak = bench_fla()
        sf_ms, sf_peak = bench_ours("sync-full")
        ar_ms, ar_peak = bench_ours("async-ring")

        speedup = (
            f"{fla_ms / ar_ms:10.2f}x"
            if (fla_ms is not None and ar_ms is not None and ar_ms > 0)
            else f"{'N/A':>11}"
        )
        fla_s = f"{fla_ms:10.3f}" if fla_ms is not None else f"{'OOM':>10}"
        sf_s = f"{sf_ms:13.3f}" if sf_ms is not None else f"{'OOM':>13}"
        ar_s = f"{ar_ms:14.3f}" if ar_ms is not None else f"{'OOM':>14}"
        fp_s = f"{fla_peak:13.1f}" if fla_peak is not None else f"{'OOM':>13}"
        sp_s = f"{sf_peak:12.1f}" if sf_peak is not None else f"{'OOM':>12}"
        ap_s = f"{ar_peak:12.1f}" if ar_peak is not None else f"{'OOM':>12}"
        print(f"{bh:4d} {t_len:7d} {fla_s} {sf_s} {ar_s} {speedup} {fp_s} {sp_s} {ap_s}")
        rows.append(
            {
                "bh": bh,
                "t": t_len,
                "fla_ms": fla_ms,
                "sync_full_ms": sf_ms,
                "async_ring_ms": ar_ms,
                "speedup_vs_fla": (fla_ms / ar_ms) if (fla_ms and ar_ms) else None,
                "fla_peak_mb": fla_peak,
                "sync_full_peak_mb": sf_peak,
                "async_ring_peak_mb": ar_peak,
            }
        )
    return {
        "skipped": False,
        "parity_max_diff": fla_max_diff,
        "parity_mean_diff": fla_mean_diff,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="KDA K1/K2 async window-pipelining experiment")
    parser.add_argument(
        "--preset",
        choices=["auto", "sm86", "l4", "a100"],
        default="auto",
        help="Hardware sweep preset (default: auto)",
    )
    parser.add_argument(
        "--compare-fla",
        action="store_true",
        help="Compare against flash-linear-attention (fla.ops.kda.chunk_kda) in E4",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional JSON output path (e.g., a100_results.json)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run reduced warmup/iters and truncated sweeps for fast smoke testing",
    )
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA device required"
    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    preset_name, cfg = resolve_preset(args.preset, props, quick=args.quick)
    warmup = 2 if args.quick else 5
    iters = 5 if args.quick else 15

    print(
        f"GPU: {props.name} (sm_{props.major}{props.minor}), "
        f"SMs={props.multi_processor_count}, L2={props.L2_cache_size // (1024 * 1024)} MB, "
        f"VRAM={props.total_memory // (1024 * 1024)} MB"
    )
    print(f"PyTorch: {torch.__version__}, Triton: {triton.__version__}, Preset: {preset_name} (quick={args.quick})")

    t0 = time.time()
    results: dict = {
        "gpu": {
            "name": props.name,
            "sm": f"{props.major}{props.minor}",
            "num_sms": props.multi_processor_count,
            "l2_bytes": props.L2_cache_size,
            "total_memory_bytes": props.total_memory,
        },
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "preset": preset_name,
        "quick": args.quick,
        "check0": check_0_numerical_parity(device),
        "e1": run_e1_sm_overlap(device, props.multi_processor_count, cfg, warmup, iters),
        "e1b": run_e1b_profiler_overlap(device, props.multi_processor_count, cfg),
        "e2": run_e2_l2_residency(device, props.L2_cache_size, cfg, warmup, iters),
        "e3": run_e3_vram_scaling(device, cfg),
        "e4": run_e4_compare_fla(device, cfg, warmup, iters) if args.compare_fla else None,
    }
    elapsed = time.time() - t0
    results["elapsed_s"] = elapsed

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved JSON results -> {args.out}")

    print(f"Done in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
