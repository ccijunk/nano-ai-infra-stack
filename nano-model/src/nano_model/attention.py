from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .config import NanoConfig
from .flash_softmax import flash_mha
from .norms import RMSNorm
from .registry import AttentionLayer, KVOrganization, register_attention
from .rotary import RotaryEmbedding


@register_attention("gqa")
class GQAAttention(AttentionLayer):
    """GQA：n_heads 个 query 头共享 n_kv_heads 个 KV 头。

    权重按 C1 存独立 q/k/v_proj（T3 侧由 loader 的 packed_modules_mapping 合并）。
    KV 组织：单池，每 token 每层 2 × n_kv_heads × head_dim × 2B(bf16)。
    """

    kv_org = KVOrganization(
        pools=1,
        per_token_bytes=lambda cfg: 2 * cfg.n_kv_heads * cfg.head_dim * 2,
        layout="paged_kt_vt",
    )

    def __init__(self, config: NanoConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.scale = config.head_dim ** -0.5

        self.q_proj = nn.Linear(config.hidden_size, config.n_heads * config.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.n_kv_heads * config.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.n_kv_heads * config.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * config.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps)
        self.rotary = RotaryEmbedding(config.head_dim, config.max_position_embeddings, config.rope_theta)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        attn_impl: str = "naive",
    ) -> torch.Tensor:
        if attn_impl not in ("naive", "flash"):
            raise NotImplementedError(f"attn_impl '{attn_impl}' 未实现（gqa 支持 naive/flash——T1e 设计 §3）")
        B, T, _ = hidden_states.shape
        q = self.q_norm(self.q_proj(hidden_states).view(B, T, self.n_heads, self.head_dim))
        k = self.k_norm(self.k_proj(hidden_states).view(B, T, self.n_kv_heads, self.head_dim))
        v = self.v_proj(hidden_states).view(B, T, self.n_kv_heads, self.head_dim)
        q, k = self.rotary(positions, q, k)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # [B, heads, T, D]
        if attn_impl == "flash":                          # flash = 执行策略（分块 online softmax），与变体正交
            o = flash_mha(q, k, v, scale=self.scale, is_causal=True)
        else:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale, enable_gqa=True)
        return self.o_proj(o.transpose(1, 2).reshape(B, T, -1))
