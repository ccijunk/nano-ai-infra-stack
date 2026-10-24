"""T1a+T1b 自检：V1–V11（t1a_core_slice.md §4）+ M1–M7（t1b_mla.md §4）。全部通过退出码 0。

用法：uv run python -m nano_model.selftest
"""

from __future__ import annotations

import copy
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
from .flash_softmax import flash_mha
from .generate import generate
from .kda import KDAAttention, kda_step
from .mla import MLAAttention
from .model import NanoModel
from .moe_ffn import MoEFFN
from .norms import RMSNorm
from .registry import build_attention, build_ffn, register_attention, registered
from .rotary import RotaryEmbedding
from .swa_csa import CSA2Pool, SWACSAAttention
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
    _check("V6 registry listing", a == ["gqa", "kda", "mla", "swa_csa"] and f == ["dense", "moe"], f"{a}/{f}")
    ok = (
        isinstance(build_attention("gqa", cfg), GQAAttention)
        and isinstance(build_attention("mla", cfg), MLAAttention)
        and isinstance(build_ffn("dense", cfg), DenseFFN)
    )
    try:
        build_attention("swa", cfg)  # 未注册名字 → KeyError（swa_csa 已注册，探针用 'swa'）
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


def v12_untied_io_rejected() -> None:
    """issue #3 回归：untied 进入 save/load IO 路径 → NotImplementedError（fail-loud，防静默丢 lm_head）。"""
    cfg = NanoConfig(vocab_size=65, tie_word_embeddings=False)
    model = NanoModel(cfg)  # untied 内存构造合法：lm_head 独立初始化，与 embed 不同源
    ok = not torch.equal(model.lm_head.weight, model.model.embed_tokens.weight)
    detail = []
    with tempfile.TemporaryDirectory() as td:
        try:
            model.save_pretrained(td)
            ok = False  # pragma: no cover
        except NotImplementedError as e:
            ok = ok and "C1" in str(e) and not Path(td, "model.safetensors").exists()
            detail.append("save 拒绝（副作用前 fail-loud）")
    with tempfile.TemporaryDirectory() as td:
        cfg.save(Path(td) / "config.json")  # 只给 config：load 应在读 safetensors 之前拒绝
        try:
            NanoModel.load_pretrained(td)
            ok = False  # pragma: no cover
        except NotImplementedError as e:
            ok = ok and "C1" in str(e)
            detail.append("load 拒绝")
    _check("V12 untied IO rejected", ok, f"{detail}（消息含 C1 依据；untied 内存构造不受影响）")


# ---------------- T1b · MLA（doc/topics/t1b_mla.md §4） ----------------


def m1_registry() -> None:
    a, _ = registered()  # 包导入已触发注册副作用
    cfg = NanoConfig(vocab_size=65)
    attn = build_attention("mla", cfg)
    org = MLAAttention.kv_org
    ok = (
        "mla" in a
        and isinstance(attn, MLAAttention)
        and org.pools == 1
        and org.per_token_bytes(cfg) == (cfg.mla_latent + cfg.mla_pe) * 2
        and org.layout == "mla_latent_pe"
    )
    _check("M1 registry+kv_org", ok, f"per_token/layer={org.per_token_bytes(cfg)}B layout={org.layout}")


def m2_materialize(device: str) -> None:
    torch.manual_seed(10)
    cfg = NanoConfig(vocab_size=65)
    attn = MLAAttention(cfg).to(device).eval()
    B, T, D = 2, 12, cfg.hidden_size
    h = torch.randn(B, T, D, device=device)
    pos = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
    with torch.no_grad():
        out = attn(pos, h, attn_impl="materialize")
        h2 = h.clone()
        h2[:, -1] += torch.randn_like(h2[:, -1])
        out2 = attn(pos, h2, attn_impl="materialize")
    shape_ok = tuple(out.shape) == (B, T, D)
    causal_ok = torch.equal(out[:, :-1], out2[:, :-1])  # 改尾 token 不动前缀
    model = NanoModel(NanoConfig(vocab_size=65, attn_impl="materialize"), attention_name="mla").to(device).eval()
    x = torch.randint(0, 65, (2, 16), device=device)
    pos16 = torch.arange(16, device=device).unsqueeze(0).expand(2, -1)
    with torch.no_grad():
        logits = model.compute_logits(model(x, pos16))
    plug_ok = tuple(logits.shape) == (2, 16, 65)  # registry 挂进 backbone 全模型可跑
    _check("M2 materialize", shape_ok and causal_ok and plug_ok,
           f"shape={tuple(out.shape)} causal={causal_ok} model-plug={plug_ok}")


def m3_rope_decoupling(device: str) -> None:
    torch.manual_seed(11)
    cfg = NanoConfig(vocab_size=65)
    attn = MLAAttention(cfg).to(device).eval()
    h = torch.randn(1, 1, cfg.hidden_size, device=device)  # 同内容向量，只换位置
    with torch.no_grad():
        qn0, qp0, ck0, kp0 = attn._qkv(torch.tensor([[0]], device=device), h)
        qn5, qp5, ck5, kp5 = attn._qkv(torch.tensor([[5]], device=device), h)
    ok = (
        torch.equal(qn0, qn5)          # nope：位置无关（吸收前提）
        and torch.equal(ck0, ck5)      # latent：位置无关
        and not torch.allclose(qp0, qp5)  # pe：被旋转
        and not torch.allclose(kp0, kp5)
    )
    _check("M3 rope decoupling", ok)


def m4_absorb_equals_materialize(device: str) -> tuple[float, float]:
    torch.manual_seed(12)
    cfg = NanoConfig(vocab_size=65)
    attn = MLAAttention(cfg).to(device).eval()
    B, T = 2, 24
    h = torch.randn(B, T, cfg.hidden_size, device=device)
    pos = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
    with torch.no_grad():
        out_mat = attn(pos, h, attn_impl="materialize")
        out_abs = attn(pos, h, attn_impl="absorb")
    fp32_diff = (out_mat - out_abs).abs().max().item()
    _check("M4 absorb==materialize", torch.allclose(out_mat, out_abs, atol=1e-5),
           f"max|d|={fp32_diff:.2e} (scale 统一 1/sqrt({attn.nope}+{attn.pe}))")
    return fp32_diff, attn


def m5_append_decode(device: str, attn: MLAAttention) -> None:
    torch.manual_seed(13)
    T = 16
    h = torch.randn(1, T, 256, device=device)
    pos = torch.arange(T, device=device).unsqueeze(0)
    with torch.no_grad():
        full = attn(pos, h, attn_impl="materialize")
        cache_c, cache_kp = None, None
        ok = True
        for t in range(T):
            step = attn(pos[:, t:t + 1], h[:, t:t + 1], attn_impl="absorb",
                        kv_c_cache=cache_c, k_pe_cache=cache_kp)
            ok = ok and torch.allclose(step, full[:, t:t + 1], atol=1e-5)
            _, _, ck, kp = attn._qkv(pos[:, t:t + 1], h[:, t:t + 1])  # cache 存旋转/归一化后形态
            cache_c = ck if cache_c is None else torch.cat([cache_c, ck], dim=1)
            cache_kp = kp if cache_kp is None else torch.cat([cache_kp, kp], dim=1)
    _check("M5 append decode", ok, f"{T} 步逐 token append ≡ full forward")


def m6_kv_accounting() -> None:
    cfg = NanoConfig(vocab_size=65)
    mla_b = MLAAttention.kv_org.per_token_bytes(cfg)
    gqa_b = GQAAttention.kv_org.per_token_bytes(cfg)
    cfg4 = NanoConfig(vocab_size=65, n_heads=4, head_dim=64)  # 头几何改变，hidden 不变
    ok = (
        mla_b == 160 and gqa_b == 256 and mla_b < gqa_b
        and MLAAttention.kv_org.per_token_bytes(cfg4) == 160          # MLA 与头数无关
        and GQAAttention.kv_org.per_token_bytes(cfg4) == 512          # GQA 随头几何变
    )
    _check("M6 kv accounting", ok, f"mla={mla_b}B gqa={gqa_b}B/token/layer")


def m6b_scale_extrapolation() -> None:
    mha_v3 = 2 * 128 * 128 * 2     # MHA：2(K+V)×128头×128维×2B(bf16)
    mla_v3 = (512 + 64) * 2        # MLA：(kv_lora_rank + qk_rope)×2B
    ratio = mha_v3 / mla_v3
    ok = round(ratio, 1) == 56.9 and mla_v3 * 57 > mha_v3 > mla_v3 * 56
    _check("M6b deepseek-scale extrapolation", ok,
           f"DeepSeek-V3 MHA={mha_v3}B vs MLA={mla_v3}B/token/layer → {ratio:.1f}x")


def m7_bf16_absorption_penalty(device: str, attn: MLAAttention, fp32_diff: float) -> None:
    torch.manual_seed(12)  # 与 M4 同 seed：h 重建一致
    B, T = 2, 24
    h = torch.randn(B, T, 256, device=device)
    pos = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
    attn_bf = copy.deepcopy(attn).to(torch.bfloat16).eval()
    with torch.no_grad():
        hb = h.to(torch.bfloat16)
        out_mat = attn_bf(pos, hb, attn_impl="materialize").float()
        out_abs = attn_bf(pos, hb, attn_impl="absorb").float()
    bf16_diff = (out_mat - out_abs).abs().max().item()
    ok = bf16_diff > fp32_diff and bf16_diff > 1e-4
    _check("M7 bf16 absorption penalty", ok,
           f"bf16 max|d|={bf16_diff:.2e} vs fp32 {fp32_diff:.2e}（吸收放大低精度误差）")


# ---------------- T1c · SWA+CSA（doc/topics/t1c_swa_csa.md §4） ----------------


def s1_registry() -> None:
    a, _ = registered()  # 包导入已触发注册副作用
    cfg = NanoConfig(vocab_size=65)
    attn = build_attention("swa_csa", cfg)
    org = SWACSAAttention.kv_org
    ok = (
        "swa_csa" in a
        and isinstance(attn, SWACSAAttention)
        and org.pools == 2
        and org.per_token_bytes(cfg) == 320  # swa 256 + cmp 折算 64
        and org.layout == "swa_window+cmp_block"
    )
    try:
        SWACSAAttention(cfg, mode="bogus")  # 非法 mode → ValueError
        ok = False
    except ValueError:
        pass
    try:
        SWACSAAttention(cfg, mode="reindex")  # 缺 pool → ValueError
        ok = False
    except ValueError:
        pass
    _check("S1 registry+kv_org", ok, f"pools=2 per_token/layer={org.per_token_bytes(cfg)}B (swa 256 + cmp 64)")


def s2_window_semantics(device: str) -> None:
    torch.manual_seed(20)
    cfg = NanoConfig(vocab_size=65, csa_topk=0)  # 纯 SWA：topk=0 跳过选择
    attn = SWACSAAttention(cfg).to(device).eval()
    T = 48
    h = torch.randn(1, T, cfg.hidden_size, device=device)
    pos = torch.arange(T, device=device).unsqueeze(0)
    with torch.no_grad():
        base = attn(pos, h)
        h2 = h.clone()
        h2[0, 8] += torch.randn_like(h2[0, 8])  # token 8 在行 ≥ 40 的窗口外
        pert = attn(pos, h2)
    ok = torch.equal(base[0, 40:], pert[0, 40:]) and not torch.allclose(base[0, 10], pert[0, 10])
    _check("S2 window semantics", ok, "改 token 8：行 40+ bitwise 不变（全量因果下必变），窗口内行 10 变")


def s3_indexer_topk(device: str) -> tuple[SWACSAAttention, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(21)
    cfg = NanoConfig(vocab_size=65)  # topk=16, ratio=4
    attn = SWACSAAttention(cfg).to(device).eval()
    B, T = 2, 128  # 32 块 > topk=16：选择真实生效；行 0-62 候选 < topk 自然截断
    h = torch.randn(B, T, cfg.hidden_size, device=device)
    pos = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
    with torch.no_grad():
        out = attn(pos, h)
    # 参考选择：同源 einsum 分数 + torch.topk（非 argsort，防同源循环论证）
    k_cmp, _ = attn._compress_blocks(h, pos)
    nb = k_cmp.shape[1]
    qf = attn._iq(pos, h)
    scores = torch.einsum("btd,bnd->btn", qf, k_cmp.reshape(B, nb, -1)) * attn.i_scale
    end = torch.arange(nb, device=device) * attn.ratio + attn.ratio - 1
    scores = scores.masked_fill(~(end.view(1, 1, nb) <= pos.unsqueeze(2)), float("-inf"))
    ref_topk = torch.topk(scores, min(attn.topk, nb), dim=-1).indices
    got_idx, got_valid = attn._dbg["cmp_idx"], attn._dbg["cmp_valid"]
    ok = True
    for b in range(B):  # 只比较选中的有效块集合（-inf 平票不比较）
        for i in range(T):
            g = set(got_idx[b, i][got_valid[b, i]].tolist())
            r = set(ref_topk[b, i][scores[b, i, ref_topk[b, i]] > float("-inf")].tolist())
            ok = ok and g == r
    _check("S3 indexer top-k", ok, f"T={T} 32 块 ≥ topk=16，逐行选中集合一致（行 0-62 自然截断）")
    return attn, h, pos, out


def s4_union_softmax_lse(device: str, attn: SWACSAAttention, h: torch.Tensor,
                         pos: torch.Tensor, out: torch.Tensor) -> None:
    """参考实现：SWA 子集局部 softmax + cmp 子集局部 softmax → log-sum-exp 重缩放合并。"""
    B, T, _ = h.shape
    device = h.device
    with torch.no_grad():
        q, k, v = attn._qkv(pos, h)
        k_cmp, v_cmp = attn._compress_blocks(h, pos)
        nb = k_cmp.shape[1]
        rep = attn.n_heads // attn.n_kv_heads
        qh = q.transpose(1, 2)                                       # [B,H,T,Dh]
        k_rep = k.repeat_interleave(rep, dim=2).transpose(1, 2)      # [B,H,T,Dh]
        v_rep = v.repeat_interleave(rep, dim=2).transpose(1, 2)
        row = torch.arange(T, device=device).view(T, 1)
        col = torch.arange(T, device=device).view(1, -1)
        band = (col <= row) & (row - col < attn.window)
        s_w = (qh @ k_rep.transpose(-2, -1) * attn.scale).masked_fill(~band, float("-inf"))
        l_w = torch.logsumexp(s_w, dim=-1)
        o_w = torch.softmax(s_w, dim=-1) @ v_rep
        idx, vmask = attn._dbg["cmp_idx"], attn._dbg["cmp_valid"]    # [B,T,topk]
        P = idx.shape[-1]
        k_sel = attn._gather_cmp(k_cmp.reshape(B, nb, -1), idx, P, T)
        v_sel = attn._gather_cmp(v_cmp.reshape(B, nb, -1), idx, P, T)
        k_sel = k_sel.repeat_interleave(rep, dim=3).permute(0, 3, 1, 2, 4)  # [B,H,T,P,Dh]
        v_sel = v_sel.repeat_interleave(rep, dim=3).permute(0, 3, 1, 2, 4)
        s_c = (torch.einsum("bhtd,bhtpd->bhtp", qh, k_sel) * attn.scale)
        s_c = s_c.masked_fill(~vmask.unsqueeze(1), float("-inf"))
        l_c = torch.logsumexp(s_c, dim=-1)                           # 空 cmp 行 = -inf
        o_c = torch.nan_to_num(torch.einsum("bhtp,bhtpd->bhtd", torch.softmax(s_c, dim=-1), v_sel))
        # LSE 重缩放合并（分块计算、数学一次归一）
        m = torch.maximum(l_w, l_c)
        l = torch.log(torch.exp(l_w - m) + torch.exp(l_c - m))
        o = (o_w * torch.exp(l_w - m).unsqueeze(-1)
             + o_c * torch.exp(l_c - m).unsqueeze(-1)) / torch.exp(l).unsqueeze(-1)
        ref = attn.o_proj(o.transpose(1, 2).reshape(B, T, -1))
    _check("S4 union softmax ≡ LSE merge", torch.allclose(out, ref, atol=1e-5),
           f"max|d|={(out - ref).abs().max():.2e}（单次 softmax 分母 = 全可见集合）")
    with torch.no_grad():  # 错误示范（打印不断言）：两次子 softmax 各自归一后直接相加
        wrong = attn.o_proj((o_w + o_c).transpose(1, 2).reshape(B, T, -1))
    print(f"     [demo] 两次子 softmax 直接相加（错误）max|d| = {(out - wrong).abs().max():.2e}")


def s5_append_decode(device: str) -> None:
    torch.manual_seed(22)
    cfg = NanoConfig(vocab_size=65)
    attn = SWACSAAttention(cfg).to(device).eval()
    T = 96  # 24 块 > topk=16
    h = torch.randn(1, T, cfg.hidden_size, device=device)
    pos = torch.arange(T, device=device).unsqueeze(0)
    with torch.no_grad():
        full = attn(pos, h)
        ck = cv = None
        kcmp_l: list[torch.Tensor] = []
        vcmp_l: list[torch.Tensor] = []
        ok = True
        for t in range(T):
            if (t + 1) % attn.ratio == 0:  # 块满即算（调用方职责，偏差③）
                blk = slice(t + 1 - attn.ratio, t + 1)
                kc, vc = attn._compress_blocks(h[:, blk], pos[:, blk])
                kcmp_l.append(kc)
                vcmp_l.append(vc)
            swa = (ck, cv) if ck is not None else (
                torch.empty(1, 0, cfg.n_kv_heads, cfg.head_dim, device=device),
                torch.empty(1, 0, cfg.n_kv_heads, cfg.head_dim, device=device),
            )
            cmp_c = (torch.cat(kcmp_l, dim=1), torch.cat(vcmp_l, dim=1)) if kcmp_l else None
            step = attn(pos[:, t:t + 1], h[:, t:t + 1], swa_cache=swa, cmp_cache=cmp_c)
            ok = ok and torch.allclose(step, full[:, t:t + 1], atol=1e-5)
            _, wk, wv = attn._qkv(pos[:, t:t + 1], h[:, t:t + 1])  # cache 存归一化+旋转后形态
            ck = wk if ck is None else torch.cat([ck, wk], dim=1)[:, -attn.window:]  # 超 W 弃头
            cv = wv if cv is None else torch.cat([cv, wv], dim=1)[:, -attn.window:]
    _check("S5 append decode", ok, f"{T} 步滚动窗口+块满即算 ≡ full forward")


def s6_decode_read_constant(device: str) -> None:
    torch.manual_seed(23)
    cfg = NanoConfig(vocab_size=65)
    attn = SWACSAAttention(cfg).to(device).eval()
    totals, widths = [], []
    with torch.no_grad():
        for N in (64, 128):  # 块数 16/32 均 ≥ topk=16
            h = torch.randn(1, N + 1, cfg.hidden_size, device=device)
            pos = torch.arange(N + 1, device=device).unsqueeze(0)
            attn(pos[:, :N], h[:, :N])  # prefill
            _, k, v = attn._qkv(pos[:, :N], h[:, :N])
            kc, vc = attn._compress_blocks(h[:, :N], pos[:, :N])
            attn(pos[:, N:], h[:, N:],
                 swa_cache=(k[:, -attn.window:], v[:, -attn.window:]),
                 cmp_cache=(kc, vc))
            totals.append(attn._dbg["win_cols"] + attn._dbg["cmp_cols"])
            widths.append(attn._dbg["scoring_width"])
    _check("S6 decode read constant", totals == [48, 48],
           f"N=64/128 每步读 {totals[0]} 条 × 256B = {totals[0] * 256}B 常数"
           f"（打分宽度 {widths} 随池增长，读取不变）")


def _ref_gather_attention(attn: SWACSAAttention, h: torch.Tensor, pos: torch.Tensor,
                          k_cmp: torch.Tensor, v_cmp: torch.Tensor,
                          cmp_idx: torch.Tensor, cmp_valid: torch.Tensor) -> torch.Tensor:
    """同语义参考实现：band mask + 逐行 gather cmp 列 + 单 softmax（向量化；手工 softmax 非 SDPA，防同源循环论证）。"""
    B, T, _ = h.shape
    device = h.device
    with torch.no_grad():
        q, k, v = attn._qkv(pos, h)
        rep = attn.n_heads // attn.n_kv_heads
        qh = q.transpose(1, 2)
        k_rep = k.repeat_interleave(rep, dim=2).transpose(1, 2)
        v_rep = v.repeat_interleave(rep, dim=2).transpose(1, 2)
        row = torch.arange(T, device=device).view(T, 1)
        col = torch.arange(T, device=device).view(1, -1)
        band = (col <= row) & (row - col < attn.window)
        s_raw = (qh @ k_rep.transpose(-2, -1) * attn.scale).masked_fill(~band, float("-inf"))
        nb = k_cmp.shape[1]
        P = cmp_idx.shape[-1]
        if P:
            k_sel = attn._gather_cmp(k_cmp.reshape(B, nb, -1), cmp_idx, P, T)
            v_sel = attn._gather_cmp(v_cmp.reshape(B, nb, -1), cmp_idx, P, T)
            k_sel = k_sel.repeat_interleave(rep, dim=3).permute(0, 3, 1, 2, 4)  # [B,H,T,P,Dh]
            v_sel = v_sel.repeat_interleave(rep, dim=3).permute(0, 3, 1, 2, 4)
            s_cmp = (torch.einsum("bhtd,bhtpd->bhtp", qh, k_sel) * attn.scale)
            s_cmp = s_cmp.masked_fill(~cmp_valid.unsqueeze(1), float("-inf"))
            p = torch.softmax(torch.cat([s_raw, s_cmp], dim=-1), dim=-1)        # 单次 softmax
            o = p[..., :T] @ v_rep + torch.einsum("bhtp,bhtpd->bhtd", p[..., T:], v_sel)
        else:
            o = torch.softmax(s_raw, dim=-1) @ v_rep
        return attn.o_proj(o.transpose(1, 2).reshape(B, T, -1))


def s7_csa2_reindex(device: str):
    torch.manual_seed(24)
    cfg = NanoConfig(vocab_size=65)  # pool=64, topk=16
    pool = CSA2Pool()
    l1 = SWACSAAttention(cfg, mode="full", pool=pool).to(device).eval()
    l2 = SWACSAAttention(cfg, mode="reindex", pool=pool).to(device).eval()
    B, T = 1, 512  # 128 块 > pool=64 > topk=16；CSA2 在 prefill 侧演示
    h = torch.randn(B, T, cfg.hidden_size, device=device)
    pos = torch.arange(T, device=device).unsqueeze(0)
    with torch.no_grad():
        l1(pos, h)
        kc, vc = l1._compress_blocks(h, pos)  # 128 块（与 l1 内部 bitwise 同：块内顺序无关）
        out2 = l2(pos, h, cmp_cache=(kc, vc))  # reindex：复用前层池，自己的 Q 池内重打分
    pi, ti = pool.pool_indices, pool.topk_indices
    nb = kc.shape[1]
    ok = torch.equal(ti, pi[:, :, : ti.shape[-1]])  # ① topk = pool 前缀（结构保证 ⊆）
    member = torch.zeros(B, T, nb, dtype=torch.bool, device=device)
    member.scatter_(dim=-1, index=pi, src=torch.ones_like(pi, dtype=torch.bool))
    l2idx, l2val = l2._dbg["cmp_idx"], l2._dbg["cmp_valid"]
    ok = ok and bool(member.gather(-1, l2idx)[l2val].all())  # ① Reindex 选中 ⊆ pool
    ok = ok and l1._dbg["scoring_width"] == 128 and l2._dbg["scoring_width"] == 64  # ③ O(N)→O(pool)
    ref = _ref_gather_attention(l2, h, pos, kc, vc, l2idx, l2val)  # ② 数值
    ok = ok and torch.allclose(out2, ref, atol=1e-5)
    _check("S7 CSA2 reindex", ok,
           f"T={T} 打分 {l1._dbg['scoring_width']}→{l2._dbg['scoring_width']}（O(N)→O(pool)），"
           f"选中⊆池，max|d|={(out2 - ref).abs().max():.2e}")
    with torch.no_grad():  # ④ 近似性演示（打印不断言）
        qf = l2._iq(pos, h)
        s_glob = torch.einsum("btd,bnd->btn", qf, kc.reshape(B, nb, -1)) * l2.i_scale
        end = torch.arange(nb, device=device) * l2.ratio + l2.ratio - 1
        s_glob = s_glob.masked_fill(~(end.view(1, 1, nb) <= pos.unsqueeze(2)), float("-inf"))
        g16 = torch.topk(s_glob, 16, dim=-1).indices
        g16v = s_glob.gather(-1, g16) > float("-inf")
        overlap = sum(
            len(set(g16[b, i][g16v[b, i]].tolist()) & set(l2idx[b, i][l2val[b, i]].tolist()))
            for b in range(B) for i in range(T)
        )
    print(f"     [demo] layer-2 全局 top-16 与池内 top-16 平均重叠 {overlap / (B * T):.1f}/16"
          f"（候选池是近似过滤，召回取决于跨层分数相关性——V4.1 取 32× 大池的原因）")
    return pool, kc, vc, h, pos


def s8_csa2_reuse(device: str, pool: CSA2Pool, kc: torch.Tensor, vc: torch.Tensor,
                  h: torch.Tensor, pos: torch.Tensor) -> None:
    cfg = NanoConfig(vocab_size=65)
    l3 = SWACSAAttention(cfg, mode="reuse", pool=pool).to(device).eval()
    with torch.no_grad():
        out3 = l3(pos, h, cmp_cache=(kc, vc))
    ok = (
        torch.equal(l3._dbg["cmp_idx"], pool.topk_indices)  # 索引 bitwise 复用
        and l3._dbg["scoring_width"] == 0                    # 零打分
    )
    ref = _ref_gather_attention(l3, h, pos, kc, vc, pool.topk_indices, l3._dbg["cmp_valid"])
    ok = ok and torch.allclose(out3, ref, atol=1e-5)
    _check("S8 CSA2 reuse", ok, "索引 bitwise == layer-1 top-k，零打分（scoring_width=0），输出 ≡ 同索引 gather 注意力")


def k1_registry() -> None:
    a, _ = registered()  # 包导入已触发注册副作用
    cfg = NanoConfig(vocab_size=65)
    attn = build_attention("kda", cfg)
    org = KDAAttention.kv_org
    ok = (
        "kda" in a
        and isinstance(attn, KDAAttention)
        and org.pools == 1
        and org.per_token_bytes(cfg) == 0  # 恒定状态：每 token 增量为零（C3 表达力缺口，设计 §3）
        and org.layout == "recurrent_state"
    )
    _check("K1 registry+kv_org", ok,
           f"per_token/layer={org.per_token_bytes(cfg)}B（恒定 {cfg.n_heads * cfg.head_dim ** 2 * 4}B/层以 layout 承载）")


def k2_dplr_equals_naive(device: str) -> None:
    torch.manual_seed(30)
    B, H, dk, dv = 2, 3, 8, 8
    S0 = torch.randn(B, H, dk, dv, device=device)
    q = torch.randn(B, H, dk, device=device)
    k = F.normalize(torch.randn(B, H, dk, device=device), dim=-1)
    v = torch.randn(B, H, dv, device=device)
    alpha = torch.rand(B, H, dk, device=device)
    beta = torch.rand(B, H, 1, device=device)
    S1, _ = kda_step(S0, q, k, v, alpha, beta)
    # 朴素公式：显式构造 (I − βkkᵀ)·Diag(α)·S + β·k·vᵀ（O(dk²dv)，非三步 DPLR 路径）
    I = torch.eye(dk, device=device).expand(B, H, dk, dk)
    E = I - beta.unsqueeze(-1) * k.unsqueeze(-1) * k.unsqueeze(-2)          # I − β·k·kᵀ
    S2 = E @ (alpha.unsqueeze(-1) * S0) + beta.unsqueeze(-1) * k.unsqueeze(-1) * v.unsqueeze(-2)
    _check("K2 DPLR ≡ naive", torch.allclose(S1, S2, atol=1e-6), f"max|d|={(S1 - S2).abs().max():.2e}")


def _ref_kda(attn: KDAAttention, h: torch.Tensor) -> torch.Tensor:
    """独立参考实现（K3）：显式 tap 求和卷积 + 手工 L2 归一化 + 朴素公式状态更新——
    与实现路径（conv1d/F.normalize/kda_step）不同源，防循环论证。仅支持 B=1。"""
    B, T, _ = h.shape
    assert B == 1
    H, dk, K = attn.n_heads, attn.head_dim, attn.kernel
    C = H * dk
    dev = h.device
    with torch.no_grad():
        kr = F.linear(h, attn.k_proj.weight).view(B, T, C)
        q = F.linear(h, attn.q_proj.weight).view(B, T, H, dk)
        v = F.linear(h, attn.v_proj.weight).view(B, T, H, dk)
        w = attn.conv.weight[:, 0, :]                                        # [C,K]
        padded = torch.cat([torch.zeros(B, K - 1, C, device=dev), kr], dim=1)
        kc = sum(w[:, j] * padded[:, j:j + T] for j in range(K))             # 显式 tap 求和（因果）
        kn = kc.view(B, T, H, dk) / kc.view(B, T, H, dk).norm(dim=-1, keepdim=True)
        qn = q / q.norm(dim=-1, keepdim=True)
        z = F.linear(F.silu(F.linear(h, attn.gate_up.weight)), attn.gate_down.weight).view(B, T, H, dk)
        al = (attn.g_min * torch.sigmoid(attn.A.exp() * z)).exp()
        be = torch.sigmoid(F.linear(h, attn.beta_proj.weight)).reshape(B, T, H, 1)
        og = torch.sigmoid(F.linear(h, attn.gate_proj.weight)).view(B, T, H, dk)
        I = torch.eye(dk, device=dev).expand(H, dk, dk)
        S = torch.zeros(H, dk, dk, device=dev)
        outs = []
        for t in range(T):
            bt = be[0, t].unsqueeze(-1)                                            # [H,1,1]
            E = I - bt * (kn[0, t].unsqueeze(-1) @ kn[0, t].unsqueeze(-2))         # I − β·k·kᵀ
            S = E @ (al[0, t].unsqueeze(-1) * S) + bt * kn[0, t].unsqueeze(-1) * v[0, t].unsqueeze(-2)
            outs.append((qn[0, t].unsqueeze(-2) @ S).squeeze(-2))                  # qᵀS [H,dv]
        o = og * attn.o_norm(torch.stack(outs, dim=0).unsqueeze(0))
        return F.linear(o.reshape(B, T, -1), attn.o_proj.weight)


def k3_full_vs_reference(device: str) -> None:
    torch.manual_seed(31)
    cfg = NanoConfig(vocab_size=65)
    attn = KDAAttention(cfg).to(device).eval()
    T = 128
    h = torch.randn(1, T, cfg.hidden_size, device=device)
    pos = torch.arange(T, device=device).unsqueeze(0)  # NoPE：位置不参与，仅接口兼容
    with torch.no_grad():
        got = attn(pos, h)
        ref = _ref_kda(attn, h)
    _check("K3 causal forward ≡ reference", torch.allclose(got, ref, atol=1e-5),
           f"max|d|={(got - ref).abs().max():.2e}")


def k4_append_decode(device: str) -> None:
    torch.manual_seed(32)
    cfg = NanoConfig(vocab_size=65)
    attn = KDAAttention(cfg).to(device).eval()
    T = 64
    h = torch.randn(1, T, cfg.hidden_size, device=device)
    pos = torch.arange(T, device=device).unsqueeze(0)
    with torch.no_grad():
        full = attn(pos, h)
        S = torch.zeros(1, attn.n_heads, attn.head_dim, attn.head_dim, device=device)
        kh = torch.zeros(1, attn.kernel - 1, attn.n_heads * attn.head_dim, device=device)
        state = (S, kh)  # 裸张量二元组，forward in-place 写回（递归态回流调用方）
        ok = True
        for t in range(T):
            step = attn(pos[:, t:t + 1], h[:, t:t + 1], state=state)
            ok = ok and torch.allclose(step, full[:, t:t + 1], atol=1e-5)
    _check("K4 append decode", ok, f"{T} 步 state 续写 ≡ full forward（含短卷积 k_hist 滚动）")


def k5_delta_rule(device: str) -> None:
    torch.manual_seed(33)
    B, H, dk, dv = 1, 2, 16, 16
    k = F.normalize(torch.randn(B, H, dk, device=device), dim=-1)
    v1 = torch.randn(B, H, dv, device=device)
    v2 = torch.randn(B, H, dv, device=device)
    ones = torch.ones(B, H, dk, device=device)
    one = torch.ones(B, H, 1, device=device)
    S = torch.zeros(B, H, dk, dv, device=device)
    S, _ = kda_step(S, k, k, v1, ones, one)
    S, _ = kda_step(S, k, k, v2, ones, one)  # 同 key 二次写入
    reread = torch.einsum("bhk,bhkd->bhd", k, S)
    _check("K5 delta rule overwrite", torch.allclose(reread, v2, atol=1e-5),
           f"max|d|={(reread - v2).abs().max():.2e}（单位范数 key：检索=新值，非历史叠加）")


def k6_channel_vs_scalar_demo(device: str) -> None:
    """notes §6 双话题场景（打印演示，不作断言）：切换处标量 α 全删 vs 逐通道 α 选择性保留。"""
    d = 8
    dev = device

    def unit(vec: list[float]) -> torch.Tensor:
        t = torch.tensor(vec, dtype=torch.float32, device=dev)
        return t / t.norm()

    k_a = unit([1, 0.1, 0, 0, 0, 0, 0, 0])
    k_b = unit([0.1, 1, 0, 0, 0, 0, 0, 0])
    k_sw = unit([0, 0, 1, 0, 0, 0, 0, 0])
    v_a = torch.tensor([3.0, 1, 0.5, 0.2, 0, 0, 0, 0], device=dev)
    v_b = torch.tensor([0.2, 4, 1, 0.3, 0, 0, 0, 0], device=dev)
    B, H = 1, 1

    def run(alpha_sw: torch.Tensor) -> tuple[list[float], list[float]]:
        S = torch.zeros(B, H, d, d, device=dev)
        ones = torch.ones(B, H, d, device=dev)
        one = torch.ones(B, H, 1, device=dev)
        for kk, vv in ((k_a, v_a), (k_b, v_b)):
            S, _ = kda_step(S, kk.view(B, H, d), kk.view(B, H, d), vv.view(B, H, d), ones, one)
        S, _ = kda_step(S, k_sw.view(B, H, d), k_sw.view(B, H, d),
                        torch.zeros(B, H, d, device=dev), alpha_sw, one)  # SWITCH：写零值擦除
        return (torch.einsum("bhk,bhkd->bhd", k_a.view(B, H, d), S)[0, 0].tolist(),
                torch.einsum("bhk,bhkd->bhd", k_b.view(B, H, d), S)[0, 0].tolist())

    ga, gb = run(torch.full((B, H, d), 0.05, device=dev))   # Gated DeltaNet：标量 α 一刀切
    ka, kb = run(torch.tensor([[[0.99, 0.99, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]]], device=dev))
    print(f"     [demo] 切换后标量 α=0.05   → A:{[round(x, 2) for x in ga[:2]]} B:{[round(x, 2) for x in gb[:2]]}"
          f"（整体衰减，全删）")
    print(f"     [demo] 切换后逐通道 α     → A:{[round(x, 2) for x in ka[:2]]} B:{[round(x, 2) for x in kb[:2]]}"
          f"（稳定通道保留，选择性遗忘）")


def k7_decay_before_correct_demo(device: str) -> None:
    """易错点演示（打印不作断言）：②纠偏读「未衰减」状态 vs 正确「先衰减再纠偏」。"""
    torch.manual_seed(34)
    B, H, dk, dv = 1, 2, 8, 8
    S0 = torch.randn(B, H, dk, dv, device=device)
    k = F.normalize(torch.randn(B, H, dk, device=device), dim=-1)
    v = torch.randn(B, H, dv, device=device)
    alpha = torch.rand(B, H, dk, device=device)
    beta = torch.rand(B, H, 1, device=device)
    S_right, _ = kda_step(S0, k, k, v, alpha, beta)
    v_old_wrong = torch.einsum("bhk,bhkd->bhd", k, S0)      # 错：读原始 S0（未衰减）
    S_wrong = (alpha.unsqueeze(-1) * S0
               - beta.unsqueeze(-1) * k.unsqueeze(-1) * v_old_wrong.unsqueeze(-2)
               + beta.unsqueeze(-1) * k.unsqueeze(-1) * v.unsqueeze(-2))
    print(f"     [demo] 纠偏读未衰减状态（顺序错误）max|d| = {(S_right - S_wrong).abs().max():.2e}"
          f"（先衰减再纠偏，顺序不可换）")


def k8_state_constant(device: str) -> None:
    cfg = NanoConfig(vocab_size=65)
    attn = KDAAttention(cfg).to(device).eval()
    H, dk, K, C = attn.n_heads, attn.head_dim, attn.kernel, attn.n_heads * attn.head_dim
    st = (torch.zeros(1, H, dk, dk, device=device), torch.zeros(1, K - 1, C, device=device))
    accounts = []
    with torch.no_grad():
        for N in (64, 256):  # 不同序列长度 → 状态 shape/字节数必须相同
            h = torch.randn(1, N, cfg.hidden_size, device=device)
            pos = torch.arange(N, device=device).unsqueeze(0)
            attn(pos, h, state=st)  # prefill 传 state：终态写回（同时覆盖该路径）
            accounts.append((tuple(st[0].shape), st[0].numel(), st[0].element_size() * st[0].numel()))
    per_tok = KDAAttention.kv_org.per_token_bytes(cfg)
    ok = accounts[0] == accounts[1] and per_tok == 0
    _check("K8 state O(1)", ok,
           f"N=64/256 state {accounts[0][0]} = {accounts[0][2]}B 恒定；per_token_bytes={per_tok}")


def k9_prefix_independence(device: str) -> None:
    torch.manual_seed(35)
    cfg = NanoConfig(vocab_size=65)
    attn = KDAAttention(cfg).to(device).eval()
    T = 48
    h = torch.randn(1, T, cfg.hidden_size, device=device)
    pos = torch.arange(T, device=device).unsqueeze(0)
    with torch.no_grad():
        base = attn(pos, h)
        h2 = h.clone()
        h2[0, 40] += torch.randn_like(h2[0, 40])  # 只改 token 40
        pert = attn(pos, h2)
    ok = torch.equal(base[0, :40], pert[0, :40]) and not torch.allclose(base[0, 45], pert[0, 45])
    _check("K9 short conv causality", ok, "改 token 40：位置 <40 输出 bitwise 不变（卷积窗口+递归均因果）")


# ---------------- T1e · MoE + flash（doc/topics/t1e_moe_flash.md §5） ----------------


def e1_registry() -> None:
    _, f = registered()  # 包导入已触发注册副作用
    cfg = NanoConfig(vocab_size=65)
    ok = f == ["dense", "moe"] and isinstance(build_ffn("moe", cfg), MoEFFN)
    model = NanoModel(NanoConfig(vocab_size=65), ffn_name="moe").eval()  # registry 直插 backbone，model.py 零改动
    x = torch.randint(0, 65, (2, 16))
    pos = torch.arange(16).unsqueeze(0).expand(2, -1)
    with torch.no_grad():
        logits = model.compute_logits(model(x, pos))
    ok = ok and tuple(logits.shape) == (2, 16, 65)
    _check("E1 registry+model plug", ok, f"ffn={f}")


def _ref_moe(ffn: MoEFFN, x: torch.Tensor) -> torch.Tensor:
    """独立参考：全专家全 token 计算 + top-2 掩码加权（einsum 无 dispatch 代码，防同源循环论证）。"""
    with torch.no_grad():
        probs = ffn.router(x).softmax(-1)
        w, ids = probs.topk(ffn.top_k, dim=-1)
        h = torch.einsum("nd,efd->nef", x, ffn.w13)         # [N,E,2I]
        g, u = h.chunk(2, dim=-1)
        y = torch.einsum("nei,edi->ned", F.silu(g) * u, ffn.w2)  # [N,E,D]
        wfull = torch.zeros_like(probs).scatter(1, ids, w)  # top-2 掩码 + 权重放置
        return (y * wfull.unsqueeze(-1)).sum(1)


def e2_dense_reference(device: str) -> None:
    torch.manual_seed(41)
    cfg = NanoConfig(vocab_size=65)
    ffn = MoEFFN(cfg).to(device).eval()
    B, T, D = 2, 128, cfg.hidden_size
    x = torch.randn(B, T, D, device=device)
    with torch.no_grad():
        got = ffn(x)
        ref = _ref_moe(ffn, x.reshape(-1, D)).view(B, T, D)
    _check("E2 moe ≡ dense reference", torch.allclose(got, ref, atol=1e-5),
           f"max|d|={(got - ref).abs().max():.2e}（dispatch vs 全专家掩码加权）")


def e3_scheme_a_equals_b(device: str) -> None:
    torch.manual_seed(42)
    cfg = NanoConfig(vocab_size=65)
    ffn = MoEFFN(cfg).to(device).eval()
    x = torch.randn(2, 48, cfg.hidden_size, device=device)  # T=48：分段数足够不均匀
    with torch.no_grad():
        a = ffn(x)
        b = ffn.forward_grouped_b(x)
        import time
        n_it = 20
        t0 = time.perf_counter()
        for _ in range(n_it):
            ffn(x)
        torch.cuda.synchronize() if device == "cuda" else None
        t_a = (time.perf_counter() - t0) / n_it * 1e3
        t0 = time.perf_counter()
        for _ in range(n_it):
            ffn.forward_grouped_b(x)
        torch.cuda.synchronize() if device == "cuda" else None
        t_b = (time.perf_counter() - t0) / n_it * 1e3
    _check("E3 scheme A ≡ B", torch.allclose(a, b, atol=1e-5), f"max|d|={(a - b).abs().max():.2e}")
    print(f"     [demo] 方案 A（逐专家 GEMM）{t_a:.2f} ms vs 方案 B（padded bmm）{t_b:.2f} ms"
          f"——notes 实测 padded 反而慢 2×（41.9 vs 82.6 ms，浪费 115% 算力），nano 规模不作硬断言")


def e4_route_balance(device: str) -> None:
    shares, auxes = [], []
    for seed in range(3):
        torch.manual_seed(40 + seed)
        cfg = NanoConfig(vocab_size=65)
        ffn = MoEFFN(cfg).to(device).eval()  # 随机 router + 随机输入 → 大数定律下近似均匀
        x = torch.randn(2, 128, cfg.hidden_size, device=device)  # N=256 slot=512，期望 64/专家
        with torch.no_grad():
            ffn(x)
        counts = ffn.last_route_counts.float()
        shares.append((counts.max() / counts.sum()).item())
        auxes.append(ffn.last_aux_loss.item())
    ok = max(shares) <= 0.5 and all(0.8 < a < 1.25 for a in auxes)
    _check("E4 route balance", ok,
           f"3 seed max share={max(shares):.2f}（≤0.5 不塌缩），aux≈{sum(auxes) / 3:.3f}"
           f"（均匀 ≈1，塌缩上界 E={cfg.moe_n_experts}）")


def e5_param_account() -> None:
    cfg = NanoConfig(vocab_size=65)
    ffn = MoEFFN(cfg)
    D, I, E, k = cfg.hidden_size, cfg.moe_intermediate, cfg.moe_n_experts, cfg.moe_top_k
    total = sum(p.numel() for p in ffn.parameters())
    ok = total == D * E + E * 3 * I * D
    _check("E5 param account", ok,
           f"总 {total:,} = router {D * E:,} + E·3·I·D {E * 3 * I * D:,}；"
           f"激活 {D * E + k * 3 * I * D:,}（k={k}）vs dense 层 {3 * cfg.intermediate_size * D:,}"
           "——总/激活两账分离（Mixtral 8x7B：46.5B/12.9B 同理）")


def e6_topk_weight_semantics(device: str) -> None:
    """手造 router logits：top-2 权重 = 全局 softmax 值（不重归一），输出只含最大两专家。"""
    torch.manual_seed(43)
    cfg = NanoConfig(vocab_size=65)
    ffn = MoEFFN(cfg).to(device).eval()
    D = cfg.hidden_size
    x0 = torch.randn(1, 1, D, device=device)
    g = torch.tensor([3.0, 1.0, 2.0, 0.5, 2.5, 0.2, 1.8, 0.8], device=device)  # E=8 互异
    with torch.no_grad():
        W = g.unsqueeze(1) * x0.reshape(1, D) / (x0.reshape(1, D) @ x0.reshape(D, 1))
        ffn.router.weight.copy_(W)                      # 使 logits = W·x0 = g
        out = ffn(x0).reshape(D)
        probs = g.softmax(-1)
        top2 = g.topk(2).indices
        ref = torch.zeros(D, device=device)
        for j in top2.tolist():                         # 只有 top-2 专家进入参考
            h = F.linear(x0.reshape(1, D), ffn.w13[j])
            gg, uu = h.chunk(2, dim=-1)
            ref = ref + probs[j] * F.linear(F.silu(gg) * uu, ffn.w2[j]).reshape(D)
    _check("E6 top-2 weight semantics", torch.allclose(out, ref, atol=1e-5),
           f"max|d|={(out - ref).abs().max():.2e}（权重 = 全局 softmax 值 "
           f"p[{top2.tolist()}]={[round(probs[j].item(), 3) for j in top2.tolist()]}，未重归一化）")


def f1_gqa_flash_equals_naive(device: str) -> None:
    torch.manual_seed(50)
    cfg = NanoConfig(vocab_size=65)
    attn = GQAAttention(cfg).to(device).eval()
    B, T = 2, 200                                       # 200 = 3×64 + 8：尾块 8 行
    h = torch.randn(B, T, cfg.hidden_size, device=device)
    pos = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
    with torch.no_grad():
        a = attn(pos, h, attn_impl="naive")
        f = attn(pos, h, attn_impl="flash")
    _check("F1 gqa flash ≡ naive", torch.allclose(a, f, atol=1e-5),
           f"T=200 尾块 8 行，max|d|={(a - f).abs().max():.2e}")


def f2_mla_flash_equals_materialize(device: str) -> None:
    torch.manual_seed(51)
    cfg = NanoConfig(vocab_size=65)
    attn = MLAAttention(cfg).to(device).eval()
    B, T = 2, 200
    h = torch.randn(B, T, cfg.hidden_size, device=device)
    pos = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
    with torch.no_grad():
        m = attn(pos, h, attn_impl="materialize")
        f = attn(pos, h, attn_impl="flash")
    _check("F2 mla flash ≡ materialize", torch.allclose(m, f, atol=1e-5),
           f"max|d|={(m - f).abs().max():.2e}（还原 k/v 后同一 flash_mha——执行策略与变体正交）")


def f3_closeout_semantics(device: str) -> None:
    cfg = NanoConfig(vocab_size=65)
    pos = torch.zeros(1, 4, dtype=torch.long, device=device)
    h = torch.randn(1, 4, cfg.hidden_size, device=device)
    ok, detail = True, []
    for name in ("kda", "swa_csa"):
        attn = build_attention(name, cfg).to(device).eval()
        try:
            with torch.no_grad():
                attn(pos, h, attn_impl="flash")
            ok = False
        except NotImplementedError as e:
            ok = ok and "豁免" in str(e)
            detail.append(f"{name} 报错含豁免理由")
    _check("F3 closeout semantics", ok, f"{detail}（收口 = 每变体对 attn_impl 有明确答复）")


def f4_memory_demo(device: str) -> None:
    """显存账面演示（打印不作断言）：手工 softmax materialize [T,T] vs flash 分块。"""
    if device != "cuda":
        print("     [demo] F4 显存账面需 GPU，当前 cpu 跳过")
        return
    torch.manual_seed(52)
    B, H, T, Dh = 1, 8, 1024, 32
    q, k, v = (torch.randn(B, H, T, Dh, device=device) for _ in range(3))
    scale = Dh ** -0.5

    def peak(fn) -> float:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        fn()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / 2 ** 20

    def manual() -> None:
        s = (q @ k.transpose(-2, -1)) * scale           # [B,H,T,T] materialize
        s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), 1), float("-inf"))
        torch.softmax(s, -1) @ v

    p_man = peak(manual)
    p_fl = peak(lambda: flash_mha(q, k, v, scale=scale, is_causal=True, block_size=64))
    print(f"     [demo] T=1024 手工 softmax materialize [T,T] = {p_man:.1f} MiB vs flash 分块 = {p_fl:.1f} MiB"
          "（不作断言；峰值张量 = [B,H,T,C]，块上限 C=64 常量即「不 materialize」的代码级证据）")


def f5_flash_q_offset(device: str) -> None:
    """issue #7① 回归：q_offset 位移因果 + 超界行 + S=0 空 KV（0/0 归 0 而非 NaN）。"""
    torch.manual_seed(53)
    B, H, Dh = 2, 4, 16
    scale = Dh ** -0.5

    def ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, off: int) -> torch.Tensor:
        """手工全量 softmax 参考（非 flash 路径，防同源循环论证）：mask k_global > off+i → -inf。"""
        Tq, S = q.shape[2], k.shape[2]
        s = q @ k.transpose(-2, -1) * scale                       # [B,H,Tq,S]
        kpos = torch.arange(S, device=q.device)
        qpos = off + torch.arange(Tq, device=q.device)
        s = s.masked_fill(kpos.unsqueeze(0) > qpos.unsqueeze(1), float("-inf"))
        return torch.softmax(s, dim=-1) @ v

    ok, detail = True, []
    # ① 位移因果：S=20 前缀缓存 + Tq=5 续写（q_offset=15，MLA flash decode 同构），行级部分遮蔽
    q = torch.randn(B, H, 5, Dh, device=device)
    k = torch.randn(B, H, 20, Dh, device=device)
    v = torch.randn(B, H, 20, Dh, device=device)
    f = flash_mha(q, k, v, scale=scale, is_causal=True, q_offset=15)
    r = ref(q, k, v, 15)
    ok = ok and torch.allclose(f, r, atol=1e-5)
    detail.append(f"q_offset=15 max|d|={(f - r).abs().max():.2e}")
    # ② 超界行：S=3 < Tq=5，尾行 qpos 越过全部 key（全可见），不得出现 NaN
    q3 = torch.randn(B, H, 5, Dh, device=device)
    k3 = torch.randn(B, H, 3, Dh, device=device)
    v3 = torch.randn(B, H, 3, Dh, device=device)
    f3 = flash_mha(q3, k3, v3, scale=scale, is_causal=True)
    r3 = ref(q3, k3, v3, 0)
    ok = ok and torch.isfinite(f3).all() and torch.allclose(f3, r3, atol=1e-5)
    detail.append("S=3<Tq=5 尾行 finite")
    # ③ S=0：空 KV → l=0 且 acc=0，safe_l 守卫后归 0 而非 NaN（0/0 回归）
    q0 = torch.randn(B, H, 2, Dh, device=device)
    k0 = torch.randn(B, H, 0, Dh, device=device)
    v0 = torch.randn(B, H, 0, Dh, device=device)
    f0 = flash_mha(q0, k0, v0, scale=scale, is_causal=True)
    ok = ok and torch.isfinite(f0).all() and torch.equal(f0, torch.zeros_like(f0))
    detail.append("S=0 → 0")
    _check("F5 flash q_offset + degenerate rows", ok, "，".join(detail))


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
    v12_untied_io_rejected()
    m1_registry()
    m2_materialize(device)
    m3_rope_decoupling(device)
    fp32_diff, mla_attn = m4_absorb_equals_materialize(device)
    m5_append_decode(device, mla_attn)
    m6_kv_accounting()
    m6b_scale_extrapolation()
    m7_bf16_absorption_penalty(device, mla_attn, fp32_diff)
    s1_registry()
    s2_window_semantics(device)
    s3_attn, s3_h, s3_pos, s3_out = s3_indexer_topk(device)
    s4_union_softmax_lse(device, s3_attn, s3_h, s3_pos, s3_out)
    s5_append_decode(device)
    s6_decode_read_constant(device)
    s7_pool, s7_kc, s7_vc, s7_h, s7_pos = s7_csa2_reindex(device)
    s8_csa2_reuse(device, s7_pool, s7_kc, s7_vc, s7_h, s7_pos)
    k1_registry()
    k2_dplr_equals_naive(device)
    k3_full_vs_reference(device)
    k4_append_decode(device)
    k5_delta_rule(device)
    k6_channel_vs_scalar_demo(device)
    k7_decay_before_correct_demo(device)
    k8_state_constant(device)
    k9_prefix_independence(device)
    e1_registry()
    e2_dense_reference(device)
    e3_scheme_a_equals_b(device)
    e4_route_balance(device)
    e5_param_account()
    e6_topk_weight_semantics(device)
    f1_gqa_flash_equals_naive(device)
    f2_mla_flash_equals_materialize(device)
    f3_closeout_semantics(device)
    f4_memory_demo(device)
    f5_flash_q_offset(device)
    print(f"\nall {len(_PASS)} checks passed (V1-V12 + M1-M7 + S1-S8 + K1-K9 + E1-E6 + F1-F5)")


if __name__ == "__main__":
    main()
