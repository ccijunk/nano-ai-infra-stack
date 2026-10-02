from __future__ import annotations

import torch
from torch import nn

from .config import NanoConfig
from .ffn import DenseFFN
from .norms import RMSNorm
from .registry import AttentionLayer, FFNLayer, build_attention, build_ffn

__all__ = ["DecoderBlock", "ModelBackbone"]


class DecoderBlock(nn.Module):
    """pre-norm + 独立 residual（同 nano-vllm Qwen3DecoderLayer 形态，qwen3.py:120-159）。"""

    def __init__(self, config: NanoConfig, attention_name: str = "gqa", ffn_name: str = "dense") -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.attn_impl = config.attn_impl
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn: AttentionLayer = build_attention(attention_name, config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp: FFNLayer = build_ffn(ffn_name, config)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            positions, self.input_layernorm(hidden_states), attn_impl=self.attn_impl
        )
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class ModelBackbone(nn.Module):
    """state_dict 键 = C1 权重表（NanoModel.model.* 前缀由外层提供）。"""

    def __init__(self, config: NanoConfig, attention_name: str = "gqa", ffn_name: str = "dense") -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DecoderBlock(config, attention_name, ffn_name) for _ in range(config.n_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states)
        return self.norm(hidden_states)
