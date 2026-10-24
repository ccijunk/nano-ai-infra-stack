"""T1b · MLA（doc/topics/t1b_mla.md §3）。

cache 只存压缩向量 [c_KV(L) ‖ k_pe(R)]，跨头共享（kv_org：单池，与头数无关）。
两条执行路径（M4 验证等价，scale 双路径统一 1/sqrt(nope+pe)）：
  materialize —— 每头显式还原 k_i=[W_UK_i·c_KV ‖ k_pe]、v_i=W_UV_i·c_KV → 标准 MHA（prefill 友好）
  absorb —— W_UK 吸收进 Q 侧（ql_nope=q_nope·W_UKᵀ），直接对 [c_KV ‖ k_pe] 做 MQA 注意力，
            attention 输出 latent 维后再过 W_UV（decode 友好；vllm mla_attention.py forward_mqa 同构）
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .config import NanoConfig
from .flash_softmax import flash_mha
from .norms import RMSNorm
from .registry import AttentionLayer, KVOrganization, register_attention
from .rotary import RotaryEmbedding


@register_attention("mla")
class MLAAttention(AttentionLayer):
    """MLA：nope/pe 通道解耦 + KV 低秩压缩。RoPE 只转 pe 通道（吸收前提）。"""

    kv_org = KVOrganization(
        pools=1,
        per_token_bytes=lambda cfg: (cfg.mla_latent + cfg.mla_pe) * 2,  # bf16
        layout="mla_latent_pe",
    )

    def __init__(self, config: NanoConfig) -> None:
        super().__init__()
        H, P, R, L = config.n_heads, config.mla_nope, config.mla_pe, config.mla_latent
        self.n_heads, self.nope, self.pe, self.latent = H, P, R, L
        self.v_dim = P  # 设计：v_head_dim = nope（DeepSeek 同构）
        self.scale = (P + R) ** -0.5  # 双路径同一 scale（勿用 sqrt(latent+pe)）

        self.q_proj = nn.Linear(config.hidden_size, H * (P + R), bias=False)
        self.q_norm = RMSNorm(P + R, config.rms_norm_eps)
        self.w_dkv = nn.Linear(config.hidden_size, L, bias=False)
        self.kv_norm = RMSNorm(L, config.rms_norm_eps)  # 只归一化 latent；k_pe 不归一化（DeepSeek 同构）
        self.w_kr = nn.Linear(config.hidden_size, R, bias=False)
        self.w_uk = nn.Parameter(torch.empty(H, L, P))  # per-head latent→nope
        self.w_uv = nn.Parameter(torch.empty(H, L, P))  # per-head latent→v_dim
        self.o_proj = nn.Linear(H * self.v_dim, config.hidden_size, bias=False)
        self.rotary = RotaryEmbedding(R, config.max_position_embeddings, config.rope_theta)
        nn.init.normal_(self.w_uk, std=0.02)  # backbone._init_weights 只覆盖 Linear/Embedding
        nn.init.normal_(self.w_uv, std=0.02)

    def _qkv(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """投影 + 解耦 RoPE。

        返回 q_nope [B,T,H,P] / q_pe [B,T,H,R]（已旋转）/ c_kv [B,T,L]（已归一化）/ k_pe [B,T,R]（已旋转）。
        cache 语义：存的是本函数输出的 c_kv 与 k_pe（归一化/旋转后形态，vllm 同构）。
        """
        B, T, _ = hidden_states.shape
        q = self.q_norm(self.q_proj(hidden_states).view(B, T, self.n_heads, self.nope + self.pe))
        q_nope, q_pe = q.split([self.nope, self.pe], dim=-1)
        c_kv = self.kv_norm(self.w_dkv(hidden_states))
        k_pe = self.w_kr(hidden_states)
        q_pe, k_pe = self.rotary(positions, q_pe, k_pe.unsqueeze(2))  # k_pe → [B,T,1,R] 广播头维
        return q_nope, q_pe, c_kv, k_pe.squeeze(2)

    def forward(
        self,
        positions: torch.Tensor,        # [B, T]
        hidden_states: torch.Tensor,    # [B, T, D]
        attn_impl: str = "materialize",
        *,
        kv_c_cache: torch.Tensor | None = None,  # [B, S, L] 历史压缩 latent（append 式 decode 用）
        k_pe_cache: torch.Tensor | None = None,  # [B, S, R] 历史 k_pe（已旋转）
    ) -> torch.Tensor:
        if attn_impl not in ("materialize", "absorb", "flash"):
            raise ValueError(
                f"MLA attn_impl '{attn_impl}' 未实现（可选 materialize/absorb/flash——"
                "flash = materialize 还原 k/v 后换 flash 内核，T1e 设计 §3）"
            )
        if (kv_c_cache is None) != (k_pe_cache is None):
            raise ValueError("kv_c_cache 与 k_pe_cache 必须同时提供")
        B, T, _ = hidden_states.shape
        q_nope, q_pe, c_kv, k_pe = self._qkv(positions, hidden_states)

        if kv_c_cache is None:
            c_all, kp_all, s_prev = c_kv, k_pe, 0
        else:
            c_all = torch.cat([kv_c_cache, c_kv], dim=1)
            kp_all = torch.cat([k_pe_cache, k_pe], dim=1)
            s_prev = kv_c_cache.shape[1]
            # append-only 前提断言（issue #7①）：下方 mask 行推导 = s_prev+i，RoPE 用真实 positions——
            # 两者不一致时可见性静默错误，快速失败优于静默错（prefill 无 cache：mask 同源 arange，无需检查）
            contig = torch.arange(s_prev, s_prev + T, device=positions.device)
            if not torch.equal(positions, contig.unsqueeze(0).expand(B, T)):
                raise ValueError(
                    f"MLA append 前提：positions 须连续（positions[b,i] == s_prev+i，s_prev={s_prev}）"
                )
        S = s_prev + T

        # 显式 causal mask（q_len=S_q 可 ≠ kv_len=S：query i 只见全局位 ≤ s_prev+i 的 key）
        # SDPA attn_mask 布局 = [query, key]：行=query，列=key，mask[i,j] = (j <= s_prev+i)
        q_idx = torch.arange(s_prev, S, device=hidden_states.device).unsqueeze(1)  # [T, 1] query 行
        k_idx = torch.arange(S, device=hidden_states.device).unsqueeze(0)          # [1, S] key 列
        mask = (k_idx <= q_idx).view(1, 1, T, S)                                   # bool，True=可见

        if attn_impl in ("materialize", "flash"):  # 还原 k/v 即标准 MHA——执行策略与变体正交（T1e 设计 §3）
            k_nope = torch.einsum("btl,hlp->bthp", c_all, self.w_uk)          # [B,S,H,P]
            v = torch.einsum("btl,hlv->bthv", c_all, self.w_uv)               # [B,S,H,V]
            k = torch.cat([k_nope, kp_all.unsqueeze(2).expand(B, S, self.n_heads, self.pe)], dim=-1)
            q = torch.cat([q_nope, q_pe], dim=-1)                             # [B,T,H,P+R]
            if attn_impl == "flash":
                o = flash_mha(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                              scale=self.scale, is_causal=True, q_offset=s_prev)
            else:
                o = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                    attn_mask=mask, scale=self.scale,
                )                                                              # [B,H,T,V]
            o = o.transpose(1, 2).reshape(B, T, self.n_heads * self.v_dim)
        else:  # absorb
            q_latent = torch.einsum("bthp,hpl->bthl", q_nope, self.w_uk.transpose(1, 2))  # q_nope·W_UKᵀ
            q = torch.cat([q_latent, q_pe], dim=-1)                           # [B,T,H,L+R]
            k = torch.cat([c_all, kp_all], dim=-1).unsqueeze(2)               # [B,S,1,L+R] 全头共享
            v = c_all.unsqueeze(2)                                            # [B,S,1,L] latent 即 V
            o = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                attn_mask=mask, scale=self.scale, enable_gqa=True,
            )                                                                  # [B,H,T,L]
            o = torch.einsum("bthl,hlv->bthv", o.transpose(1, 2), self.w_uv)  # 输出侧上投影
            o = o.reshape(B, T, self.n_heads * self.v_dim)
        return self.o_proj(o)
