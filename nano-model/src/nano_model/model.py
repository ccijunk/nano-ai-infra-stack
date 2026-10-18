from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file, save_file

from .block import ModelBackbone
from .config import NanoConfig

DTYPE_MAP = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}


class NanoModel(nn.Module):
    """decoder-only transformer（RMSNorm / RoPE / GQA / SwiGLU）+ tied lm_head。

    untied 仅内存构造合法（实验用）；save/load IO 路径显式拒绝——C1 §键表只定义
    tied 落盘规则，静默按 tied 处理会丢 lm_head（issue #3，方向 b）。
    训练态自包含：无 context、无 paged KV cache、无 TP（T3 以适配器桥接，见设计文档 §5）。
    """

    def __init__(self, config: NanoConfig, attention_name: str = "gqa", ffn_name: str = "dense") -> None:
        super().__init__()
        self.config = config
        self.model = ModelBackbone(config, attention_name, ffn_name)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """input_ids/positions: [B, T] -> hidden [B, T, D]。"""
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """hidden [B, T, D] -> logits [B, T, V]（tied 时复用 embed 权重）。"""
        return self.lm_head(hidden_states)

    @torch.no_grad()
    def save_pretrained(self, out_dir: str | Path) -> Path:
        """C1：model.safetensors（bf16）+ config.json。键带 `model.` 前缀；tied 时不存 lm_head。

        untied 显式拒绝（issue #3 方向 b）：任何文件系统副作用之前 fail-loud。
        """
        if not self.config.tie_word_embeddings:
            raise NotImplementedError(
                "save_pretrained 仅支持 tie_word_embeddings=True（C1 §键表只定义 tied 落盘："
                "lm_head 不存，加载方自行绑定 embed_tokens）；untied 落盘 = issue #3 方向 a，"
                "未来 Topic 再议——现在显式拒绝，防 lm_head 静默丢失"
            )
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dtype = DTYPE_MAP[self.config.dtype]
        state = {
            k: v.detach().to(dtype).cpu()
            for k, v in self.state_dict().items()
            if not k.startswith("lm_head.")  # tied 权重与 embed 同源，按 C1 不落盘
        }
        save_file(state, out_dir / "model.safetensors", metadata={"format": "pt"})
        self.config.save(out_dir / "config.json")
        return out_dir

    @classmethod
    def load_pretrained(
        cls,
        in_dir: str | Path,
        attention_name: str = "gqa",
        ffn_name: str = "dense",
    ) -> "NanoModel":
        """按 C1 严格加载：缺 key / 多余 key 都报错（契约：未知 key 不跳过）。

        返回 fp32 模型（存储 bf16 → 计算侧转 fp32；训练可用 autocast 自选）。
        """
        in_dir = Path(in_dir)
        config = NanoConfig.load(in_dir / "config.json")
        if not config.tie_word_embeddings:
            raise NotImplementedError(
                "load_pretrained 仅支持 tie_word_embeddings=True（C1 §键表只定义 tied 形态："
                "lm_head 不存，随 embed_tokens 绑定同步）；untied = issue #3 方向 a，未来 Topic 再议"
            )
        model = cls(config, attention_name, ffn_name)
        state = load_file(in_dir / "model.safetensors", device="cpu")
        backbone_state = {k.removeprefix("model."): v for k, v in state.items()}
        model.model.load_state_dict(backbone_state, strict=True)  # tied lm_head 随 embed 自动同步
        return model.to(torch.float32)
