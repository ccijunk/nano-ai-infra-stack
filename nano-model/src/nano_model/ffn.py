from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .config import NanoConfig
from .registry import FFNLayer, register_ffn


@register_ffn("dense")
class DenseFFN(FFNLayer):
    """SwiGLU：down( silu(gate(x)) * up(x) )。T1e 将挂 MoE 变体。"""

    def __init__(self, config: NanoConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))
