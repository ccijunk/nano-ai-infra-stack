from __future__ import annotations

import torch
from torch import nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """[x1, x2] -> [-x2, x1]（HF Qwen3 同款 rotate_half 约定，dim=-1 对半分）。"""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """RoPE：q_p·k_{p+r} 只依赖相对位移 r（V5 验证此不变性）。"""

    def __init__(self, head_dim: int, max_position: int, base: float = 10000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_position).float()
        freqs = torch.outer(t, inv_freq)  # [max_position, head_dim // 2]
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(
        self,
        positions: torch.Tensor,   # [B, T]
        q: torch.Tensor,           # [B, T, H, D]
        k: torch.Tensor,           # [B, T, KV, D]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos = self.cos_cached[positions].to(q.dtype)   # [B, T, D/2]
        sin = self.sin_cached[positions].to(q.dtype)
        cos = torch.cat((cos, cos), dim=-1).unsqueeze(2)  # [B, T, 1, D]
        sin = torch.cat((sin, sin), dim=-1).unsqueeze(2)
        return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
