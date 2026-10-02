"""C3 registry —— 变体在此挂载，NanoModel 零改动消费（doc/topics/t1a_core_slice.md §3）。

代码即规范：新增变体（T1b MLA / T1c SWA+CSA2 / T1d KDA / T1e MoE）只写新文件 +
register 装饰器，不改本文件、不改 model.py。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, ClassVar

import torch
from torch import nn

from .config import NanoConfig


@dataclass(frozen=True)
class KVOrganization:
    """每变体声明自己的 KV 组织——下游 KVCacheManager 分池依据（T3 消费）。

    per_token_bytes：每 token **每层** 的 KV 字节数（全模型 = ×n_layers）。
    layout：cache 张量组织描述；T3 block manager 按 pools 数建池。
    """

    pools: int
    per_token_bytes: Callable[[NanoConfig], int]
    layout: str


class AttentionLayer(nn.Module):
    """注意力变体基类。变体必须以类属性 kv_org 声明 KV 组织。"""

    kv_org: ClassVar[KVOrganization]

    def forward(
        self,
        positions: torch.Tensor,      # [B, T] 绝对位置
        hidden_states: torch.Tensor,  # [B, T, D]
        attn_impl: str = "naive",     # 执行策略插槽：T1a 仅 naive，T1e 扩展 flash
    ) -> torch.Tensor:
        raise NotImplementedError


class FFNLayer(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


_ATTENTIONS: dict[str, type[AttentionLayer]] = {}
_FFNS: dict[str, type[FFNLayer]] = {}


def register_attention(name: str) -> Callable:
    def deco(cls: type[AttentionLayer]) -> type[AttentionLayer]:
        if name in _ATTENTIONS:
            raise ValueError(f"attention '{name}' already registered")
        _ATTENTIONS[name] = cls
        return cls

    return deco


def register_ffn(name: str) -> Callable:
    def deco(cls: type[FFNLayer]) -> type[FFNLayer]:
        if name in _FFNS:
            raise ValueError(f"ffn '{name}' already registered")
        _FFNS[name] = cls
        return cls

    return deco


def build_attention(name: str, config: NanoConfig) -> AttentionLayer:
    if name not in _ATTENTIONS:
        raise KeyError(f"unknown attention '{name}'; registered: {sorted(_ATTENTIONS)}")
    return _ATTENTIONS[name](config)


def build_ffn(name: str, config: NanoConfig) -> FFNLayer:
    if name not in _FFNS:
        raise KeyError(f"unknown ffn '{name}'; registered: {sorted(_FFNS)}")
    return _FFNS[name](config)


def registered() -> tuple[list[str], list[str]]:
    """返回 (attention 名单, ffn 名单)，供自检与文档。"""
    return sorted(_ATTENTIONS), sorted(_FFNS)
