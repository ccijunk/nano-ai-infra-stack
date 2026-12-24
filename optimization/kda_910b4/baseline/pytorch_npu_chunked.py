#!/usr/bin/env python3
"""Frozen Tier 1 strong baseline: vectorized PyTorch NPU chunked KDA (aclnn Cube/Vector).

No token-level Python loop: processes CHUNK tokens in parallel per chunk using batched
torch.matmul (aclnnMatMul), cumsum, exp, and log2(CHUNK)-step lower-triangular inversion.
Supports CHUNK in {16, 64} and symmetric preallocated (Scope A) or E2E [B,T,H,D] (Scope B) ABI.
"""

from __future__ import annotations

import math

import torch


@torch.no_grad()
def pytorch_chunked_kda_bh(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    state: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized chunked KDA on [BH, T, D] layout (Scope A: preallocated out/state supported)."""
    bh, t_len, d = q.shape
    dev = q.device
    if out is None:
        out = torch.empty_like(q)
    if state is None:
        S = torch.zeros((bh, d, d), dtype=torch.float32, device=dev)
    else:
        state.zero_()
        S = state

    steps = int(math.log2(chunk_size))
    assert (1 << steps) == chunk_size, "chunk_size must be a power of 2"

    strict_lower = torch.tril(
        torch.ones((chunk_size, chunk_size), device=dev, dtype=torch.bool), diagonal=-1
    )
    inc_lower = torch.tril(
        torch.ones((chunk_size, chunk_size), device=dev, dtype=torch.bool), diagonal=0
    )
    eye = torch.eye(chunk_size, device=dev, dtype=torch.float32).unsqueeze(0)

    num_chunks = math.ceil(t_len / chunk_size)
    for c in range(num_chunks):
        t0 = c * chunk_size
        t1 = min(t_len, t0 + chunk_size)
        n = t1 - t0

        qc = q[:, t0:t1, :].float()
        kc = k[:, t0:t1, :].float()
        vc = v[:, t0:t1, :].float()
        gc = g[:, t0:t1, :].float()
        bc = beta[:, t0:t1].float()

        if n < chunk_size:
            pad = chunk_size - n
            qc = torch.cat([qc, torch.zeros((bh, pad, d), device=dev)], dim=1)
            kc = torch.cat([kc, torch.zeros((bh, pad, d), device=dev)], dim=1)
            vc = torch.cat([vc, torch.zeros((bh, pad, d), device=dev)], dim=1)
            gc = torch.cat([gc, torch.zeros((bh, pad, d), device=dev)], dim=1)
            bc = torch.cat([bc, torch.zeros((bh, pad), device=dev)], dim=1)

        G = torch.cumsum(gc, dim=1)
        g_last = G[:, -1, :]
        exp_G = torch.exp(G)
        exp_neg_G = torch.exp(-G)
        decay_last = torch.exp(g_last)
        k_decay = kc * torch.exp(g_last.unsqueeze(1) - G)

        q_d = qc * exp_G
        k_d = kc * exp_G
        k_u = kc * exp_neg_G

        kkt = torch.bmm(k_d, k_u.transpose(1, 2))
        A = torch.where(strict_lower, bc.unsqueeze(-1) * kkt, torch.zeros_like(kkt))
        qkt = torch.bmm(q_d, k_u.transpose(1, 2))
        mqk = torch.where(inc_lower, qkt, torch.zeros_like(qkt))

        inv = eye - A
        p = torch.bmm(A, A)
        inv = torch.bmm(inv, eye + p)
        for _ in range(steps - 2):
            p = torch.bmm(p, p)
            inv = torch.bmm(inv, eye + p)

        w_down = torch.bmm(inv, bc.unsqueeze(-1) * k_d).to(torch.bfloat16)
        u = torch.bmm(inv.to(torch.bfloat16), (vc * bc.unsqueeze(-1)).to(torch.bfloat16)).float()

        S_bf16 = S.to(torch.bfloat16)
        v_new = u - torch.bmm(w_down, S_bf16).float()
        v_new_bf16 = v_new.to(torch.bfloat16)
        o_c = (
            torch.bmm(q_d.to(torch.bfloat16), S_bf16).float()
            + torch.bmm(mqk.to(torch.bfloat16), v_new_bf16).float()
        )
        out[:, t0:t1, :].copy_(o_c[:, :n, :].to(torch.bfloat16))
        S.mul_(decay_last.unsqueeze(-1)).add_(
            torch.bmm(k_decay.to(torch.bfloat16).transpose(1, 2), v_new_bf16).float()
        )

    return out, S


@torch.no_grad()
def pytorch_chunked_kda_bthd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scope B E2E [B, T, H, D] wrapper (includes layout transpose + output allocation)."""
    bsz, t_len, h, d = q.shape
    qb = q.permute(0, 2, 1, 3).reshape(bsz * h, t_len, d).contiguous()
    kb = k.permute(0, 2, 1, 3).reshape(bsz * h, t_len, d).contiguous()
    vb = v.permute(0, 2, 1, 3).reshape(bsz * h, t_len, d).contiguous()
    gb = g.permute(0, 2, 1, 3).reshape(bsz * h, t_len, d).contiguous()
    bb = beta.permute(0, 2, 1).reshape(bsz * h, t_len).contiguous()
    ob, st = pytorch_chunked_kda_bh(qb, kb, vb, gb, bb, chunk_size=chunk_size)
    out = ob.view(bsz, h, t_len, d).permute(0, 2, 1, 3).contiguous()
    return out, st.view(bsz, h, d, d)
