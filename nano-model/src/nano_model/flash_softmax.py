"""T1e · flash 执行策略（doc/topics/t1e_moe_flash.md §3）——执行策略，非变体。

分块 online softmax（flash-2 数学，纯 PyTorch）：外环 KV 块，running max/sum，acc 加权累积
——与 T1c S4 的 LSE 重缩放合并同族数学。不 materialize [Tq, S]：峰值张量 =
[B,H,Tq,block_size]，block_size=64 常量即「不 materialize」的代码级证据。
挂载：GQAAttention.forward / MLAAttention materialize 路径（还原 k/v 后即标准 MHA——
执行策略与变体正交）；absorb / KDA / SWA+CSA 不走本模块（收口豁免见各变体报错消息）。
"""

from __future__ import annotations

import torch


def flash_mha(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    is_causal: bool = True,
    q_offset: int = 0,
    block_size: int = 64,
) -> torch.Tensor:
    """分块 online softmax 注意力。[B,H,Tq,Dhq] / [B,H,S,Dhk] / [B,H,S,Dhv] 进出（返回 [B,H,Tq,Dhv]）。

    scale 必传（GQA=1/√head_dim，MLA=1/√(nope+pe)——两变体各自持有，内核不做假设）。
    n_kv < n_q 时块内 repeat_interleave（GQA；MLA materialize 后本就等头数）。
    q_offset：query 全局起始位（前缀缓存场景 S = q_offset + Tq，可见性 k_global ≤ q_offset + i）。
    m_safe：全遮行 exp(-inf − (-inf)) = nan，m=-inf 时按 0 处理。因果 + q_offset ≥ 0 下每行至少
    可见 key 0（终态 l > 0）；S=0 时空 KV l=0 ⟺ acc=0，safe_l 守卫归 0 而非 NaN（issue #7①）。
    """
    B, H, Tq, _ = q.shape
    S = k.shape[2]
    rep = H // k.shape[1]
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)

    m = torch.full((B, H, Tq), float("-inf"), device=q.device, dtype=q.dtype)  # running max
    l = torch.zeros(B, H, Tq, device=q.device, dtype=q.dtype)                  # running sum（分母）
    acc = torch.zeros(B, H, Tq, v.shape[-1], device=q.device, dtype=q.dtype)   # 加权输出累积

    for s in range(0, S, block_size):                    # 外环 KV 块（远块整块 p=0，不做显式跳过）
        e = min(s + block_size, S)
        kb, vb = k[:, :, s:e], v[:, :, s:e]
        scores = (q @ kb.transpose(-2, -1)) * scale      # [B,H,Tq,C] 块内才分配——不 materialize [Tq,S]
        if is_causal:
            kpos = torch.arange(s, e, device=q.device)
            qpos = q_offset + torch.arange(Tq, device=q.device)
            scores = scores.masked_fill(kpos.unsqueeze(0) > qpos.unsqueeze(1), float("-inf"))
        m_new = torch.maximum(m, scores.amax(dim=-1))    # running max
        m_safe = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), m_new)
        p = torch.exp(scores - m_safe.unsqueeze(-1))     # 全遮行 → 0
        alpha = torch.exp(m - m_safe)                    # 旧累积重缩放（首块前 m=-inf → alpha=0）
        l = l * alpha + p.sum(dim=-1)
        acc = acc * alpha.unsqueeze(-1) + p @ vb
        m = m_new
    # l=0 ⟺ acc=0（空 KV/全遮：p≡0，重缩放链路恒 0；p ≤ 1 故 l 上溢需 >65504 可见 key，fp16 也不可达）
    # → 单 where 足够：0/0 归 0 而非 NaN（issue #7①）
    safe_l = torch.where(l > 0, l, torch.ones_like(l))
    return acc / safe_l.unsqueeze(-1)
