# T1b · MLA（Multi-head Latent Attention）设计

状态：DESIGN 冻结（2026-10-03，变体线；评审追加 M6b/M7 后 sign-off）｜实现：`nano-model/src/nano_model/mla.py`（新文件，C3 注册挂载）
上游消费：T3 block manager（按 kv_org 分池）；不参与训练（PLAN：变体用固定随机权重验证正确性）。

## 1. what / why

MLA 解决的问题：**KV cache 容量与多头的矛盾**。MHA/GQA 中每个 token 每层要存 `n_kv_heads × head_dim × 2`（K+V），且随头数增长；MLA 把 KV 压缩成一个**跨头共享的 latent 向量** `c_KV = W_DKV·h`（每 token 每层只存一份），各头的 K/V 由 per-head 上投影矩阵 `W_UK_i / W_UV_i` 从 latent 还原。缓存只存 `[c_KV ‖ k_pe]`。

RoPE 与压缩的矛盾：RoPE 是位置相关的旋转，若对压缩前的 K 施加 RoPE，`W_UK` 无法吸收进 Q 侧（旋转矩阵随位置变化，不与 W_UK 交换）。DeepSeek 的解法：**通道解耦**——nope 通道（no position embedding，可被吸收）+ pe 通道（rope position embedding，单独小维度直存缓存）。这就是 T1a V5 已验证的「RoPE 位置混合必须隔离到专用 pe 通道」结论的落地（harness 内部 scratch/mla_rope_decoupled_verify.py，公开仓库不可见）。

两条执行路径（本 Topic 的核心验证对象）：
- **materialize**（compute-friendly，prefill 用）：每头显式还原 `k_i = [W_UK_i·c_KV ‖ k_pe]`、`v_i = W_UV_i·c_KV`，退化为标准 MHA。
- **absorb**（data-movement friendly，decode 用）：把 `W_UK` 吸收进 Q 侧 `q_latent_i = q_nope_i·W_UK_i`，直接对共享缓存 `[c_KV ‖ k_pe]` 做 MQA 式注意力，输出再过 `W_UV`。

分数恒等式（两路径等价的依据）：`q_latent_i·c_KV + q_pe·k_pe = q_nope_i·(W_UK_i·c_KV) + q_pe·k_pe`——同一标量分数，scale 均为 `(nope+pe)^-0.5`。

## 2. 结构与维度（DESIGN 定稿）

| 量 | 符号 | nano 值 | DeepSeek-V3 对照值 |
|---|---|---|---|
| 每 head nope 维 | qk_nope_head_dim | 32 | 128 |
| 每 head pe 维（q/k 共用） | qk_rope_head_dim | 16 | 64 |
| KV latent 秩 | kv_lora_rank | 64 | 512 |
| v head 维 | v_head_dim | = nope = 32 | 128 |
| 头数 | n_heads | 8（沿用 config） | 128 |

压到 nope=32/pe=16/latent=64 是 nano 尺度（原 512/64 相对 hidden=256 装不下）；**形状关系全部保真**，只缩数值。

### 权重与前向形状（B=batch, T=seq, H=n_heads=8）

| 步骤 | 算子 | 形状 |
|---|---|---|
| q 投影 | `q_proj: hidden → H×(nope+pe)` | [B,T,256]→[B,T,H,48]，q_norm(RMSNorm 48) 后拆 q_nope[32]/q_pe[16] |
| KV 压缩 | `w_dkv: hidden → latent` | [B,T,256]→[B,T,64]，kv_norm(RMSNorm 64) 得 c_KV |
| k_pe | `w_kr: hidden → pe` | [B,T,256]→[B,T,16]，不归一化，仅 RoPE |
| RoPE | 仅 pe 通道：q_pe、k_pe 旋转，nope 通道不动 | rotate_half 于 16 维（chunk 8+8） |
| materialize | per-head `W_UK_i: latent→nope`、`W_UV_i: latent→v_dim` | k_i=[B,H,T,48]，v_i=[B,H,T,32] → SDPA MHA (is_causal) |
| absorb | `q_nope·W_UK_i → q_latent[H,64]`，与 `[c_KV‖k_pe]`（80 维，跨头共享）MQA 注意力 | 输出 o_latent_i[B,H,T,64] → `·W_UV_i → [B,H,T,32]` → concat → o_proj |
| 输出 | `o_proj: H×v_dim → hidden` | [B,T,256]→[B,T,256]（与 block 残差无缝） |

归一化位置对齐 DeepSeek（repos/vllm `vllm/model_executor/models/deepseek_v2.py:524,608`）：`kv_a_layernorm` 只作用于 latent，k_pe 不归一化只旋转；nano 无 q-lora 压缩，q_norm 取 per-head 48 维整体（归一化在 nope/pe 拆分之前，对应 DeepSeek「归一化后再拆分」的次序）。

### nano 简化点（显式声明，非遗漏）

1. **无 q-lora 压缩**（DeepSeek 有 q_lora_rank=1536 的 q 侧低秩）：q 压缩影响参数量/算力，不影响 KV cache 大小——缓存叙事与本 Topic 验证无关，砍。
2. **无 MQA 共享键的专门 cache 槽**：缓存张量即 `[B,T,latent+pe]` 裸张量，append/replay 由 selftest 手搓；cache 管理归 T3（block manager 按 kv_org 建池）。
3. **不落盘**：变体不参与训练不导出 safetensors → **C1 零变更**。若未来导出 MLA 模型，C1 需 root 线扩 key 表（契约流程）。

## 3. 接口签名

```python
# nano-model/src/nano_model/mla.py（新文件；__init__.py 增一行 import 触发注册副作用）
@register_attention("mla")
class MLAAttention(AttentionLayer):
    kv_org = KVOrganization(
        pools=1,
        per_token_bytes=lambda cfg: (cfg.mla_latent + cfg.mla_pe) * 2,  # bf16：(64+16)*2 = 160 B/token/层
        layout="mla_latent_pe",
    )
    def __init__(self, config: NanoConfig) -> None: ...
    def forward(self, positions, hidden_states, attn_impl: str = "materialize") -> torch.Tensor:
        ...  # attn_impl ∈ {"materialize", "absorb"}；其他值 ValueError（GQA 的 "naive" 对 MLA 无意义）
```

config.py 扩展（共享文件，默认值向后兼容，GQA 路径与 C1 现有 46-key 表零影响）：

```python
mla_nope: int = 32        # qk_nope_head_dim
mla_pe: int = 16          # qk_rope_head_dim（q/k 共用）
mla_latent: int = 64      # kv_lora_rank
```

`model.py / registry.py 零改动`（C3 约束：变体只加文件 + 注册装饰器）。

## 4. 验证标准（机器可验证；M = MLA 系，接续 T1a V1–V11）

| # | 断言 | 方法 |
|---|---|---|
| M1 | 注册与 KV 声明 | `import nano_model` → `"mla" ∈ registered()[0]`；`build_attention("mla", cfg)` 成功；`kv_org.per_token_bytes(cfg) == 160`、`layout == "mla_latent_pe"`、`pools == 1` |
| M2 | materialize 前向正确性 | 输出形状 [B,T,hidden]；因果性：修改 t 后的输入不改变 t 前输出（逐位相等） |
| M3 | RoPE 通道解耦 | 同内容向量换位置：q 的 nope 32 维逐位不变、pe 16 维改变（k_pe 同理）——T1a V5 的 MLA 版 |
| M4 | **absorb ≡ materialize** | 同权重同输入双路径输出 `allclose(atol=1e-5, fp32)`（分数恒等式的数值落地，本 Topic 核心验证） |
| M5 | append decode 一致性 | absorb 路径 + 裸张量 cache 逐 token append，逐步输出与 materialize full-forward 对应步 logits 一致（T1a V4 的 MLA 版） |
| M6 | KV 账（T3 消费证据） | `per_token_bytes(mla_cfg)=160 < per_token_bytes(gqa_cfg)=256`，且 latent 与头数无关（改 n_heads 账不变） |
| M6b | 尺度外推（缩维补偿，2026-10-03 评审追加） | 公式外推 DeepSeek-V3 真实尺度 KV 账：MHA `2·H·D·2 = 2×128×128×2 = 65536 B` vs MLA `(L+P)·2 = (512+64)×2 = 1152 B`，比值 ≈ 56.9×（纯算术断言，无 GPU）——把 nano 账变成尺度感知的账 |
| M7 | 低精度吸收损失（缩维补偿，评审追加） | 同权重 cast bf16 双跑 materialize/absorb：`bf16_maxdiff > fp32_maxdiff` 且 > 1e-4——把「吸收放大低精度误差、融合 W_UQ/W_UK 破坏 prefill/decode 权重共享」（生产教训）变成 nano 可复现实验 |

全部 fp32 跑（随机权重；M7 例外，显式 bf16）；device 跟随 `torch.cuda.is_available()`（T1a 惯例）。

## 5. 源码映射

| nano 机制 | 生产参照（harness repos/，只读） | 备注 |
|---|---|---|
| absorb 路径（W_UK 吸收进 Q，BMM） | `repos/vllm vllm/model_executor/layers/attention/mla_attention.py:99`（`q_nope·W_UK` einsum/BMM，q_nope 进入 latent 空间） | VERIFY 时钉行号 |
| materialize / absorb 双路径定位 | 同上文件（prefill 走 materialize MHA，decode 走 absorbed MQA——数据搬运 vs 计算 的取舍） | |
| 结构与归一化位置 | `repos/vllm vllm/model_executor/models/deepseek_v2.py:476,480,524,608`（qk_rope_head_dim / kv_lora_rank / kv_a_layernorm 仅作用 latent） | |
| 单池缓存 `[c_KV ‖ k_pe]` | vLLM MLA 后端族 `vllm/v1/attention/backends/mla/`（flashattn_mla.py / triton_mla.py 等，cache 只存压缩 KV） | |
| RoPE 解耦结论 | harness 内部 `scratch/mla_rope_decoupled_verify.py`、`notes/`（公开仓库不可见，仅 DESIGN 引用） | |
