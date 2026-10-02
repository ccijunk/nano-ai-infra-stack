from __future__ import annotations

import torch

from .config import NanoConfig


@torch.no_grad()
def generate(
    model: NanoModel,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 32,
) -> str:
    """naive greedy：全量重算、batch=1、无 KV cache（T3 换 paged 路径）。同 prompt 结果逐位确定（V11）。"""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    ids = tokenizer.encode(prompt)
    for _ in range(max_new_tokens):
        ctx = ids[-model.config.max_position_embeddings:]
        x = torch.tensor([ctx], dtype=torch.long, device=device)
        positions = torch.arange(len(ctx), device=device).unsqueeze(0)
        logits = model.compute_logits(model(x, positions)[0, -1])
        ids.append(int(logits.argmax(dim=-1)))
    if was_training:
        model.train()
    return tokenizer.decode(ids)
