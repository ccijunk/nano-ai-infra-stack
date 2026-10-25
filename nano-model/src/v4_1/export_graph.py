"""把官方 DeepSeek-V4.1 实现导出成 Netron 可交互浏览的图。

数据源 = `official/` 下的官方仓库代码（`inference/model.py` 等，未改一行），
不是手写模型。导出前做两件事：

  1. 给 `kernel.py` 里的 6 个 TileLang kernel 装 CPU 等价 shim —— 它们只在 GPU 上
     可用，其中 `hc_split_sinkhorn` 按官方 kernel 的公式在 torch 里逐行复刻，
     `sparse_attn` 用零输出占位（拓扑保留、数值无意义，仅用于看结构）；
  2. 把 `torch.inference_mode` 置为 no-op、`sample` 换成 argmax，
     否则 trace 会被 inference tensor 与随机采样打断。

用法：

    docker run --rm -v $PWD:/pkg -w /pkg/src/v4_1 nano-stack/viz:v41 \
      python3.12 export_graph.py --format torchscript --out figures/deepseek_v41.pt

然后用 Netron 浏览（浏览器可缩放）：

    docker run --rm -p 8081:8081 -v $PWD/src/v4_1/figures:/models \
      python:3.12-slim bash -c 'pip install -q netron && netron --host 0.0.0.0 /models/deepseek_v41.pt'
    # open http://localhost:8081
"""

from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
OFFICIAL = HERE / "official"


def _hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    """官方 `kernel.hc_split_sinkhorn` 的 torch 等价实现（kernel.py:407-474）。"""
    b, s, _ = mixes.shape
    pre = torch.sigmoid(mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])
    comb = mixes[..., 2 * hc_mult :] * hc_scale[2] + hc_base[2 * hc_mult :]
    comb = comb.view(b, s, hc_mult, hc_mult)
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def install_cpu_shims() -> None:
    """在 import model 之前把 kernel 模块替换成 CPU 版。"""
    k = types.ModuleType("kernel")

    def act_quant(x, *a, **kw):
        return x, None

    def fp4_act_quant(x, *a, **kw):
        return x, None

    def _gemm(x, scale, weight, weight_scale, *a, **kw):
        # fp8/fp4 权重路径在 bf16 下不会走到；保留形状即可
        return F.linear(x.float(), weight.float())

    k.act_quant = act_quant
    k.fp4_act_quant = fp4_act_quant
    k.fp8_gemm = _gemm
    k.fp4_gemm = _gemm
    k.hc_split_sinkhorn = _hc_split_sinkhorn

    def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
        # 稀疏注意力 kernel 在 CPU 上不可用：零占位，仅保留 [b,s,h,d] 拓扑
        return torch.zeros_like(q)

    k.sparse_attn = sparse_attn
    sys.modules["kernel"] = k


def build_args(dim: int = 256, n_layers: int = 4, seq: int = 32):
    from model import ModelArgs

    return ModelArgs(
        max_batch_size=1,
        max_seq_len=seq * 2,
        dtype="bf16",
        expert_dtype=None,
        vocab_size=1024,
        dim=dim,
        moe_inter_dim=dim * 2,
        n_layers=n_layers,
        n_mtp_layers=1,
        n_heads=8,
        n_routed_experts=8,
        n_activated_experts=2,
        q_lora_rank=dim // 4,
        head_dim=64,
        rope_head_dim=16,
        o_groups=4,
        o_lora_rank=dim // 4,
        window_size=16,
        # 4 主干 + 1 MTP：0/2/1 三种层型都出现
        compress_ratios=(0, 2, 1, 1, 0),
        kv_source_layers=(1, 2),
        index_source_layers=(1, 2),
        index_n_heads=2,
        index_head_dim=32,
        index_topk=8,
        candidate_source_layer=2,
        candidate_topk_blocks=8,
        candidate_block_size=2,
        hc_mult=2,
        hc_sinkhorn_iters=3,
        engram_layer_ids=(2,),
        engram_num_embeddings=(4096,),
        engram_max_ngram_size=3,
        engram_vocab_size=512,
        engram_n_heads=1,
        engram_head_dim=dim,
        engram_compressed_vocab_size=1024,
        vision_n_layers=0,
        dspark_block_size=0,
        dspark_target_layer_ids=(),
    )


def load_tokenizer():
    """engram 的 token 压缩表需要真 tokenizer；路径可由 $V41_TOKENIZER 覆盖。"""
    path = Path(os.environ.get("V41_TOKENIZER", OFFICIAL / "tokenizer.json"))
    if not path.exists():
        return None
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    # engram 需要 PreTrainedTokenizer 接口（len() + backend_tokenizer）
    return PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_file(str(path)))


def patch_tensor_factories() -> None:
    """Netron 的 TorchScript 解析器不支持 float8/complex 存储，建图时映射成 bf16。

    官方代码里 `ParallelEmbedding` 的权重（model.py:309）与 fp4 scale 常量
    （model.py:223/231）是硬编码 fp8 的，与 args.dtype 无关。
    """
    bad = {torch.float8_e4m3fn, torch.float8_e8m0fnu, torch.float8_e5m2}
    for name in ("empty", "zeros", "ones"):
        orig = getattr(torch, name)

        def make(orig=orig):
            def wrapped(*a, **kw):
                if kw.get("dtype") in bad:
                    kw["dtype"] = torch.bfloat16
                return orig(*a, **kw)

            return wrapped

        setattr(torch, name, make())


def unwrap_inference_mode(mod) -> None:
    """去掉官方方法上的 @torch.inference_mode 装饰器。

    直接改写 torch.inference_mode 会破坏 torch.export 自身用它做上下文管理的逻辑，
    所以只在类上把被装饰的方法换回原函数。
    """
    for obj in vars(mod).values():
        if isinstance(obj, type):
            for name, fn in list(vars(obj).items()):
                if callable(fn) and hasattr(fn, "__wrapped__"):
                    setattr(obj, name, fn.__wrapped__)


def patch_rope(official) -> None:
    """把复数版 RoPE 换成等价的实数实现（Netron 不支持 complex64 存储）。

    对齐 official/model.py:367-405：freqs 仍按原公式算（含 YaRN），
    只是把 complex 换成 [..., cos, sin] 末维 2 的实数张量。
    """
    import math

    def precompute(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow):
        freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        if original_seq_len > 0:
            def corrected_dim(rotations):
                return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

            low = max(math.floor(corrected_dim(beta_fast)), 0)
            high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
            ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
            smooth = 1 - ramp
            freqs = freqs / factor * (1 - smooth) + freqs * smooth
        freqs = torch.outer(torch.arange(seqlen), freqs)
        return torch.stack((torch.cos(freqs), torch.sin(freqs)), dim=-1)

    def apply_rotary_emb(x, freqs, inverse=False):
        y = x
        pairs = x.float().unflatten(-1, (-1, 2))
        cos, sin = freqs[..., 0], freqs[..., 1]
        if inverse:
            sin = -sin
        if pairs.ndim == 4:  # [b, s, d/2, 2]
            cos = cos.view(1, pairs.size(1), pairs.size(2))
            sin = sin.view(1, pairs.size(1), pairs.size(2))
        else:  # [b, s, h, d/2, 2]
            cos = cos.view(1, pairs.size(1), 1, pairs.size(3))
            sin = sin.view(1, pairs.size(1), 1, pairs.size(3))
        real, imag = pairs[..., 0], pairs[..., 1]
        out = torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1)
        y.copy_(out.flatten(-2))
        return y

    official.precompute_freqs_cis = precompute
    official.apply_rotary_emb = apply_rotary_emb


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="导出官方 V4.1 实现供 Netron 浏览")
    ap.add_argument("--format", choices=["torchscript", "onnx", "tensorboard"], default="torchscript")
    ap.add_argument("--out", type=Path, default=HERE / "figures" / "deepseek_v41.pt")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    args = ap.parse_args(argv)

    torch.set_default_dtype(torch.bfloat16)
    install_cpu_shims()
    patch_tensor_factories()
    sys.path.insert(0, str(OFFICIAL))

    import model as official
    import engram as official_engram
    official.sample = lambda logits, temperature=1.0: logits.argmax(dim=-1)
    patch_rope(official)
    unwrap_inference_mode(official)
    unwrap_inference_mode(official_engram)

    cfg = build_args(args.dim, args.layers)
    tokenizer = load_tokenizer()
    if tokenizer is not None:
        from dataclasses import replace

        from engram import build_compressed_token_map

        _, compressed_vocab = build_compressed_token_map(tokenizer)
        cfg = replace(cfg, engram_compressed_vocab_size=compressed_vocab)
    net = official.Transformer(cfg, tokenizer=tokenizer).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 8))

    class Wrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids):
            _, logits, _ = self.inner(input_ids, 0)
            return logits

    wrapped = Wrapper(net).eval()
    with torch.no_grad():
        wrapped(ids)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.format == "torchscript":
        traced = torch.jit.trace(wrapped, (ids,), strict=False)
        traced.save(str(args.out))
    elif args.format == "onnx":
        torch.onnx.export(wrapped, (ids,), str(args.out.with_suffix(".onnx")), opset_version=17)
    else:
        # TensorBoard 走 autograd 图，不受 Netron 的 aten 算子白名单限制
        from torch.utils.tensorboard import SummaryWriter

        logdir = args.out.parent / "tb"
        writer = SummaryWriter(str(logdir))
        with torch.no_grad():
            writer.add_graph(wrapped, ids)
        writer.close()
        args.out = logdir
        print(f"OK {logdir}")
        return 0
    print(f"OK {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
