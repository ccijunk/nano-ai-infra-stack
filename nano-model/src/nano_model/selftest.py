"""T1a 自检：V1–V11（doc/topics/t1a_core_slice.md §4）。全部通过退出码 0。

用法：uv run python -m nano_model.selftest
"""

from __future__ import annotations

import sys
import tempfile
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .attention import GQAAttention
from .block import ModelBackbone
from .config import NanoConfig
from .ffn import DenseFFN
from .generate import generate
from .model import NanoModel
from .norms import RMSNorm
from .registry import build_attention, build_ffn, register_attention, registered
from .rotary import RotaryEmbedding
from .tokenizer import CharTokenizer

CORPUS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CORPUS_PATH = DATA_DIR / "tiny_shakespeare.txt"

_PASS: list[str] = []


def _check(name: str, cond: bool, detail: str = "") -> None:
    if not cond:
        print(f"FAIL {name} {detail}")
        sys.exit(1)
    _PASS.append(name)
    print(f"PASS {name} {detail}")


def _load_corpus() -> str:
    if not CORPUS_PATH.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        print(f"downloading corpus -> {CORPUS_PATH}")
        urllib.request.urlretrieve(CORPUS_URL, CORPUS_PATH)
    return CORPUS_PATH.read_text()


def v1_shapes(device: str) -> None:
    cfg = NanoConfig(vocab_size=65)
    model = NanoModel(cfg).to(device)
    x = torch.randint(0, 65, (2, 16), device=device)
    pos = torch.arange(16, device=device).unsqueeze(0).expand(2, -1)
    logits = model.compute_logits(model(x, pos))
    _check("V1 shapes", tuple(logits.shape) == (2, 16, 65), f"{tuple(logits.shape)}")


def v2_causality(device: str) -> None:
    cfg = NanoConfig(vocab_size=65)
    model = NanoModel(cfg).to(device).eval()
    x = torch.randint(0, 65, (1, 8), device=device)
    pos = torch.arange(8, device=device).unsqueeze(0)
    h1 = model(x, pos)
    x2 = x.clone()
    x2[0, -1] = (x2[0, -1] + 7) % 65
    h2 = model(x2, pos)
    _check("V2 causality", torch.equal(h1[0, :7], h2[0, :7]))


def v3_gqa_semantics(device: str) -> None:
    torch.manual_seed(0)
    cfg = NanoConfig(vocab_size=65)
    attn = GQAAttention(cfg).to(device).eval()
    B, T, D = 2, 8, cfg.hidden_size
    h = torch.randn(B, T, D, device=device)
    pos = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)

    with torch.no_grad():
        got = attn(pos, h)
        # 参考实现：显式 repeat_interleave + 手工 softmax（非 SDPA，防同源循环论证）
        q = attn.q_norm(attn.q_proj(h).view(B, T, cfg.n_heads, cfg.head_dim))
        k = attn.k_norm(attn.k_proj(h).view(B, T, cfg.n_kv_heads, cfg.head_dim))
        v = attn.v_proj(h).view(B, T, cfg.n_kv_heads, cfg.head_dim)
        q, k = attn.rotary(pos, q, k)
        rep = cfg.n_heads // cfg.n_kv_heads
        k = k.repeat_interleave(rep, dim=2).transpose(1, 2)  # [B, H, T, Dh]
        v = v.repeat_interleave(rep, dim=2).transpose(1, 2)
        q = q.transpose(1, 2)
        scores = q @ k.transpose(-2, -1) * attn.scale
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))
        scores = scores.masked_fill(~mask, float("-inf"))
        ref = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(B, T, D)
        ref = attn.o_proj(ref)
    _check("V3 gqa semantics", torch.allclose(got, ref, atol=1e-5), f"max|d|={(got - ref).abs().max():.2e}")


def v4_rmsnorm(device: str) -> None:
    torch.manual_seed(1)
    x = torch.randn(4, 16, 64, device=device)
    w = torch.randn(64, device=device)
    norm = RMSNorm(64, 1e-6).to(device)
    with torch.no_grad():
        norm.weight.copy_(w)
        got = norm(x)
        ref = x.float() / torch.sqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w
    _check("V4 rmsnorm", torch.allclose(got, ref, atol=1e-5))


def v5_rope_invariance(device: str) -> None:
    torch.manual_seed(2)
    rope = RotaryEmbedding(32, 128, 10000.0).to(device)
    q0 = torch.randn(1, 1, 2, 32, device=device)  # 固定内容对——不变性针对同一向量换绝对位置
    k0 = torch.randn(1, 1, 2, 32, device=device)

    def score(p: int, r: int) -> torch.Tensor:
        with torch.no_grad():
            rq, rk = rope(
                torch.tensor([[p, p + r]], device=device),
                q0.expand(1, 2, 2, 32),
                k0.expand(1, 2, 2, 32),
            )
            return (rq[0, 0] * rk[0, 1]).sum(-1)  # rot(q,p)·rot(k,p+r)

    ok = True
    for p in range(16):
        for r in range(16 - p):
            ok = ok and torch.allclose(score(p, r), score(0, r), atol=1e-4)  # == q·rot(k,r)
    _check("V5 rope invariance", ok)


def v6_registry() -> None:
    cfg = NanoConfig(vocab_size=65)
    a, f = registered()
    _check("V6 registry listing", a == ["gqa"] and f == ["dense"], f"{a}/{f}")
    ok = isinstance(build_attention("gqa", cfg), GQAAttention) and isinstance(build_ffn("dense", cfg), DenseFFN)
    try:
        build_attention("mla", cfg)
        ok = False
    except KeyError:
        pass
    try:
        register_attention("gqa")(GQAAttention)  # 重名注册 → ValueError
        ok = False
    except ValueError:
        pass
    org = GQAAttention.kv_org
    ok = ok and org.pools == 1 and org.per_token_bytes(cfg) == 2 * cfg.n_kv_heads * cfg.head_dim * 2
    _check("V6 registry rules", ok, f"per_token/layer={org.per_token_bytes(cfg)}B")


def v7_c1_conformance() -> None:
    cfg = NanoConfig(vocab_size=65)
    model = NanoModel(cfg)
    with tempfile.TemporaryDirectory() as td:
        model.save_pretrained(td)
        sd = load_file(f"{td}/model.safetensors")
        expect: dict[str, tuple[int, ...]] = {
            "model.embed_tokens.weight": (65, 256),
            "model.norm.weight": (256,),
        }
        for i in range(cfg.n_layers):
            p = f"model.layers.{i}."
            expect.update({
                p + "input_layernorm.weight": (256,),
                p + "self_attn.q_proj.weight": (256, 256),
                p + "self_attn.k_proj.weight": (64, 256),
                p + "self_attn.v_proj.weight": (64, 256),
                p + "self_attn.o_proj.weight": (256, 256),
                p + "self_attn.q_norm.weight": (32,),
                p + "self_attn.k_norm.weight": (32,),
                p + "post_attention_layernorm.weight": (256,),
                p + "mlp.gate_proj.weight": (768, 256),
                p + "mlp.up_proj.weight": (768, 256),
                p + "mlp.down_proj.weight": (256, 768),
            })
        ok = set(sd) == set(expect) and all(tuple(sd[k].shape) == s for k, s in expect.items())
        ok = ok and all(sd[k].dtype == torch.bfloat16 for k in sd)
        ok = ok and "lm_head.weight" not in sd  # tied 不存
        import json
        cj = json.loads((Path(td) / "config.json").read_text())
        ok = ok and cj == model.config.to_dict()
    _check("V7 C1 conformance", ok, f"{len(expect)} keys, bf16")


def v8_roundtrip(device: str) -> None:
    torch.manual_seed(3)
    model = NanoModel(NanoConfig(vocab_size=65)).to(device).eval()
    x = torch.randint(0, 65, (1, 8), device=device)
    pos = torch.arange(8, device=device).unsqueeze(0)
    with torch.no_grad():
        base = model.compute_logits(model(x, pos)).cpu()
    with tempfile.TemporaryDirectory() as td:
        model.save_pretrained(td)
        m2 = NanoModel.load_pretrained(td).to(device).eval()
        m3 = NanoModel.load_pretrained(td).to(device).eval()
        with torch.no_grad():
            l2 = m2.compute_logits(m2(x, pos)).cpu()
            l3 = m3.compute_logits(m3(x, pos)).cpu()
    deterministic = torch.equal(l2, l3)
    close = (l2 - base).abs().max().item() < 1e-2
    _check("V8 roundtrip", deterministic and close,
           f"load==load bitwise; max|d| vs fp32={(l2 - base).abs().max():.2e}")


def v9_tokenizer() -> None:
    text = _load_corpus()[:5000]
    tok = CharTokenizer.from_text(text)
    sample = text[:200]
    ok = tok.decode(tok.encode(sample)) == sample and tok.vocab_size == len(set(text[:5000]))
    with tempfile.TemporaryDirectory() as td:
        tok.save(f"{td}/vocab.json")
        tok2 = CharTokenizer.load(f"{td}/vocab.json")
        ok = ok and tok2.encode(sample) == tok.encode(sample)
    _check("V9 tokenizer", ok, f"vocab={tok.vocab_size}")


def v10_training_smoke(device: str) -> None:
    text = _load_corpus()
    tok = CharTokenizer.from_text(text)
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    cfg = NanoConfig(vocab_size=tok.vocab_size)
    model = NanoModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    B, T, steps = 8, 128, 50
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, len(ids) - T - 1, (B,))
        gather = torch.arange(T)
        x = ids[idx[:, None] + gather].to(device)
        y = ids[idx[:, None] + 1 + gather].to(device)
        pos = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        logits = model.compute_logits(model(x, pos))
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    ok = losses[-1] < 0.9 * losses[0]
    _check("V10 train smoke", ok, f"loss {losses[0]:.3f} -> {losses[-1]:.3f} (ln(V)={torch.log(torch.tensor(float(cfg.vocab_size))):.2f})")


def v11_generate(device: str) -> None:
    text = _load_corpus()
    tok = CharTokenizer.from_text(text)
    model = NanoModel(NanoConfig(vocab_size=tok.vocab_size)).to(device).eval()
    g1 = generate(model, tok, "First Citizen:\n", max_new_tokens=24)
    g2 = generate(model, tok, "First Citizen:\n", max_new_tokens=24)
    _check("V11 generate", g1 == g2 and g1.startswith("First Citizen:\n"), f"len={len(g1)}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"selftest device={device}")
    v1_shapes(device)
    v2_causality(device)
    v3_gqa_semantics(device)
    v4_rmsnorm(device)
    v5_rope_invariance(device)
    v6_registry()
    v7_c1_conformance()
    v8_roundtrip(device)
    v9_tokenizer()
    v10_training_smoke(device)
    v11_generate(device)
    print(f"\nall {len(_PASS)} checks passed (V1-V11)")


if __name__ == "__main__":
    main()
