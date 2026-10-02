# C1 · 权重契约（weight format）

状态：T1a 冻结（DESIGN 2026-10-02，VERIFY 通过后生效）｜消费者：T2（存档）、T3/T4（加载）
基座事实：nano-vllm `nanovllm/utils/loader.py:12-28` 直接加载本表命名的 safetensors（HF Qwen3 约定，q/k/v 由其 packed_modules_mapping 合并）——T3 适配退化为 config 构造。

## 命名约定

HF Qwen3 风格；`{i}` = 层号 0..n_layers-1。除注明外 dtype = **bfloat16**。

```
model.embed_tokens.weight                        [vocab_size, 256]
model.layers.{i}.input_layernorm.weight          [256]
model.layers.{i}.self_attn.q_proj.weight         [256, 256]     # n_heads(8) × head_dim(32)
model.layers.{i}.self_attn.k_proj.weight         [64, 256]      # n_kv_heads(2) × head_dim(32)
model.layers.{i}.self_attn.v_proj.weight         [64, 256]
model.layers.{i}.self_attn.o_proj.weight         [256, 256]
model.layers.{i}.self_attn.q_norm.weight         [32]           # on head_dim（Qwen3 忠实）
model.layers.{i}.self_attn.k_norm.weight         [32]
model.layers.{i}.post_attention_layernorm.weight [256]
model.layers.{i}.mlp.gate_proj.weight            [768, 256]
model.layers.{i}.mlp.up_proj.weight              [768, 256]
model.layers.{i}.mlp.down_proj.weight            [256, 768]
model.norm.weight                                [256]
```

- `lm_head.weight`：**不存**（tie_word_embeddings=true，加载方自行绑定 embed_tokens）
- shape 记法 = PyTorch `weight.shape`（out, in）

## 侧车文件 config.json（与 safetensors 同目录）

字段与 `NanoConfig` 一一对应：`vocab_size, hidden_size, n_layers, n_heads, n_kv_heads,
head_dim, intermediate_size, rms_norm_eps, rope_theta, max_position_embeddings,
tie_word_embeddings, dtype, attn_impl`。
**vocab_size 必须与 tokenizer vocab.json 一致**（T2 训练语料 = tiny-shakespeare char-level）。

## 兼容性规则

- 本表是**超集基线**：T1b–e 新变体新增 key 必须带变体前缀（如 `self_attn.mla.*`），不得复用/改义既有 key
- 未知 key：加载方**报错**而非跳过（防静默错配）
- dtype 变更（如 fp32 调试档）只能改 config.dtype，key/shape 表不变

## 变更流程

C1 属 root 线写域：改本文件 = root 线 Topic（走四步，升版本号，通知全部线消费者）。

| 版本 | 日期 | 变更 |
|---|---|---|
| 1 | 2026-10-02 | 初版（T1a DESIGN） |
